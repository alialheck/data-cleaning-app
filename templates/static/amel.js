/* Shared motion.  Transform / opacity only (plus one-off SVG line drawing), and
   everything degrades to a static page without GSAP.  With "reduce motion" on,
   movement is replaced by plain fades; only the progress ring still turns. */
(function () {
    "use strict";
    const g = window.gsap;
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const on = Boolean(g) && !still;
    const $$ = (sel, root) => [...(root || document).querySelectorAll(sel)];
    const format = n => Number(n).toLocaleString("en-US");
    let spins = [];

    function intro() {
        const targets = $$("[data-anim]");
        if (!on) {
            if (g) g.fromTo(targets, { autoAlpha: 0 }, { autoAlpha: 1, duration: .6, stagger: .08 });
            else targets.forEach(n => { n.style.visibility = "visible"; });
            return;
        }
        const pick = name => targets.filter(n => n.dataset.anim === name);

        // the logo assembles: rings draw in, then the heart arrives and beats softly
        g.fromTo(".arc", { strokeDashoffset: 101 },
            { strokeDashoffset: 0, duration: 1.4, ease: "power3.inOut", stagger: .1 });
        g.fromTo(".heart", { scale: 0 }, { scale: 1, duration: .9, delay: .8, ease: "back.out(1.6)" });
        g.timeline({ repeat: -1, repeatDelay: 2.2, delay: 2.4 })
            .to(".heart", { scale: 1.06, duration: .22, ease: "sine.out" })
            .to(".heart", { scale: 1, duration: .5, ease: "sine.inOut" });
        spins = [
            g.to(".ring-outer", { rotation: 360, duration: 90, ease: "none", repeat: -1 }),
            g.to(".ring-inner", { rotation: -360, duration: 70, ease: "none", repeat: -1 }),
        ];

        g.timeline({ defaults: { duration: .7, ease: "power3.out" } })
            .fromTo(pick("hero"), { autoAlpha: 0, y: 24 }, { autoAlpha: 1, y: 0, stagger: .1 }, 0)
            .fromTo(pick("rise"), { autoAlpha: 0, y: 36 },
                { autoAlpha: 1, y: 0, stagger: .1, clearProps: "transform" }, .25);
    }

    function countUp(node, delay) {
        const end = Number(node.dataset.count);
        if (!Number.isFinite(end)) return;
        node.textContent = format(end);
        if (!on || end < 2) return;
        const state = { v: 0 };
        g.to(state, {
            v: end, duration: 1, delay: delay || 0, ease: "power2.out",
            onUpdate: () => { node.textContent = format(Math.round(state.v)); },
        });
    }

    function bars(root) {
        // only the rows near the top are ever seen animating; skip the rest
        const list = $$(".bar i", root).slice(0, 25);
        if (on && list.length) g.from(list, { scaleX: 0, duration: .8, delay: .3, ease: "power2.out", stagger: .03 });
    }

    /* Reveal content added or shown after load. */
    function reveal(root) {
        $$("[data-count]", root).forEach(n => countUp(n, .2));
        if (!g) return;
        const kids = root.children.length > 1 ? [...root.children] : [root];
        g.from(kids, { autoAlpha: 0, y: still ? 0 : 22, duration: .5, ease: "power3.out", stagger: .07, clearProps: "all" });
        if (on) $$(".banner path", root).forEach(p =>
            g.fromTo(p, { strokeDashoffset: 1 }, { strokeDashoffset: 0, duration: .6, delay: .25, ease: "power2.inOut" }));
    }

    /* Working state: the header rings speed up and the marker's ring turns. */
    let loops = [];
    function busy(box, active) {
        box.classList.toggle("busy", active);
        box.setAttribute("aria-busy", String(active));
        if (!g) return;
        spins.forEach(s => g.to(s, { timeScale: active ? 14 : 1, duration: 1.2, ease: "power2.inOut", overwrite: true }));
        loops.forEach(l => l.kill());
        loops = [];
        const spin = box.querySelector(".emblem svg"), mark = box.querySelector(".emblem img");
        if (!spin) return;
        g.set([spin, mark], { clearProps: "transform" });
        if (!active) return;
        loops.push(g.to(spin, { rotation: 360, duration: still ? 2.4 : 1.2, ease: "none", repeat: -1 }));
        if (on) loops.push(g.to(mark, { scale: 1.1, duration: .5, ease: "sine.inOut", repeat: -1, yoyo: true }));
    }

    /* Mark stages before `current` done, and let the Amel mark travel down to it. */
    let marker = null, at = 0;
    function stage(current) {
        const stages = $$(".stage");
        const from = marker ? marker.getBoundingClientRect().top + scrollY : null;
        stages.forEach((li, i) => {
            li.classList.toggle("done", i + 1 < current);
            li.classList.toggle("current", i + 1 === current);
            li.classList.toggle("todo", i + 1 > current);
            if (i + 1 === current) li.setAttribute("aria-current", "step");
            else li.removeAttribute("aria-current");
        });
        if (!marker) marker = document.getElementById("marker").content.firstElementChild.cloneNode(true);
        if (at === current) return;
        at = current;
        stages[current - 1].querySelector(".node").append(marker);
        if (!on || from === null) return;
        g.set(marker, { clearProps: "transform" });
        // FLIP: measured after the caller's own layout changes in this frame
        requestAnimationFrame(() => {
            const to = marker.getBoundingClientRect().top + scrollY;
            g.fromTo(marker, { y: from - to }, { y: 0, duration: .9, ease: "power3.inOut", clearProps: "transform" });
        });
    }

    function scrollTo(node) {
        node.scrollIntoView({ behavior: still ? "auto" : "smooth", block: "start" });
    }

    /* Session ended: sign in, then come back to this page. */
    function signIn() {
        location.assign("/login?next=" + encodeURIComponent(location.pathname + location.search));
    }

    /* Number of open access requests (administrator only). */
    function badge(n) {
        $$("[data-badge]").forEach(b => {
            b.hidden = !n;
            b.textContent = n > 99 ? "99+" : n;
            b.title = `${n} open access request${n === 1 ? "" : "s"}`;
        });
    }

    function theme() {
        const root = document.documentElement, buttons = $$("[data-theme-set]");
        function apply(name, save) {
            if (name === "dark") root.dataset.theme = "dark"; else delete root.dataset.theme;
            document.getElementById("themeColor").content = name === "dark" ? "#0e2138" : "#ffffff";
            buttons.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.themeSet === name)));
            if (save) try { localStorage.setItem("theme", name); } catch (e) { /* private window */ }
        }
        apply(root.dataset.theme || "light");
        buttons.forEach(b => { b.onclick = () => apply(b.dataset.themeSet, true); });
        // keep other open tabs in step
        addEventListener("storage", e => { if (e.key === "theme") apply(e.newValue === "dark" ? "dark" : "light"); });
    }

    function profile() {
        const btn = document.getElementById("profileBtn"), menu = document.getElementById("profileMenu");
        if (!btn) return;
        function open(state) {
            menu.hidden = !state;
            btn.setAttribute("aria-expanded", String(state));
            if (state && g) g.fromTo(menu, { autoAlpha: 0, y: still ? 0 : -8 },
                { autoAlpha: 1, y: 0, duration: .22, ease: "power2.out", clearProps: "all" });
        }
        btn.onclick = () => open(menu.hidden);
        addEventListener("click", e => { if (!e.target.closest(".profile")) open(false); });
        addEventListener("keydown", e => {
            if (e.key === "Escape" && !menu.hidden) { open(false); btn.focus(); }
        });
        document.getElementById("signOut").onclick = async e => {
            e.target.disabled = true;
            try { await fetch("/api/auth/logout", { method: "POST" }); } catch (err) { console.error(err); }
            location.assign("/login");
        };
        if (document.querySelector("[data-badge]") && location.pathname !== "/admin") {
            fetch("/api/admin/users?limit=1").then(r => r.ok ? r.json() : null)
                .then(d => { if (d) badge(d.pending); }).catch(() => {});
        }
    }

    window.Amel = { badge, bars, busy, format, reveal, scrollTo, signIn, stage };
    theme();
    profile();
    intro();
})();
