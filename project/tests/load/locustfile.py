"""Load test: one person's whole visit, every answer checked.

Never run it against the real data.  Start a separate copy with its own folders
and databases, make the accounts with ``seed.py`` there, then:

    locust -f tests/load/locustfile.py --headless -u 100 -r 20 -t 60s --host https://localhost:8447

Everybody uploads the SAME file name on purpose; the downloaded file must hold
this person's rows and nobody else's.
"""

import itertools
import os
import random

from locust import FastHttpUser, between, events, task

PEOPLE = int(os.environ.get("PEOPLE", "500"))
ROWS = int(os.environ.get("ROWS", "1000"))
CITIES = ["Beirut", "بيروت", "Tripoli", "طرابلس", "Saida", "صيدا", "Tyre", "صور"]
wrong = {"rows of somebody else, or missing": 0}
_numbers = itertools.count()


def dataset(person: int) -> bytes:
    rnd = random.Random(person)
    rows = ["full_name,age,gender,city,phone,income,visit_date,weight"]
    for i in range(ROWS):
        rows.append(",".join([
            f"owner{person}-{i}", rnd.choice([str(rnd.randint(1, 90)), "", "N/A", "٢٥"]),
            rnd.choice(["Male", "female", "ذكر", "أنثى"]), rnd.choice(CITIES),
            f"03{rnd.randint(100000, 999999)}",
            rnd.choice([f'"$1,{rnd.randint(100, 999)}"', "ERROR", "850.5"]),
            f"{rnd.randint(1, 28):02d}/{rnd.randint(1, 12):02d}/2025", f"{rnd.randint(3, 90)} kg"]))
    return ("\n".join(rows) + "\n").encode()


@events.quitting.add_listener
def report(environment, **_):
    print("INTEGRITY", wrong)


class Person(FastHttpUser):
    insecure = True            # the app's own certificate
    wait_time = between(1, 3)

    def on_start(self):
        self.n = next(_numbers)
        self.cookie = {"cookie": f"__Host-amel_session=session-{self.n % PEOPLE}"}
        self.form = {**self.cookie, "Content-Type": "multipart/form-data; boundary=BB"}
        head = (b'--BB\r\nContent-Disposition: form-data; name="file"; filename="survey.csv"\r\n'
                b"Content-Type: text/csv\r\n\r\n")
        self.data = head + dataset(self.n) + b"\r\n--BB--\r\n"

    def call(self, method, path, name, headers=None, **kw):
        with self.client.request(method, path, name=name, catch_response=True,
                                 headers=headers or self.cookie, **kw) as r:
            if r.status_code in (429, 503):
                r.failure(f"refused politely ({r.status_code})")
            elif r.status_code != 200:
                r.failure(f"error {r.status_code}")
            else:
                return r
        return None

    @task
    def visit(self):
        self.call("GET", "/", "open")
        r = self.call("POST", "/upload", "upload", headers=self.form, data=self.data)
        if not r:
            return
        name = r.json()["filename"]
        self.wait()
        if not self.call("GET", f"/api/profile/{name}", "profile"):
            return
        self.wait()
        r = self.call("POST", f"/clean/{name}", "clean", json={})
        if not r:
            return
        r = self.call("GET", f"/download/{r.json()['filename']}", "download")
        if r and not (r.content.count(f"owner{self.n}-".encode()) == r.content.count(b"owner") == ROWS):
            wrong["rows of somebody else, or missing"] += 1
