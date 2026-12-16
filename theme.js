// Light by default; the choice is remembered on this device.
(function () {
    var root = document.documentElement;
    var btn = document.querySelector(".theme-toggle");
    if (!btn) return;
    function sync() {
        var dark = root.dataset.theme === "dark";
        btn.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
        btn.title = dark ? "Light mode" : "Dark mode";
    }
    btn.addEventListener("click", function () {
        var dark = root.dataset.theme !== "dark";
        if (dark) root.dataset.theme = "dark"; else delete root.dataset.theme;
        try { localStorage.setItem("theme", dark ? "dark" : "light"); } catch (e) {}
        sync();
    });
    // Pages restored by the Back button, or open in other tabs, follow the latest choice.
    function follow() {
        var saved = null;
        try { saved = localStorage.getItem("theme"); } catch (e) {}
        if (saved === "dark") root.dataset.theme = "dark"; else delete root.dataset.theme;
        sync();
    }
    window.addEventListener("pageshow", follow);
    window.addEventListener("storage", function (e) { if (e.key === "theme") follow(); });
    sync();
})();
