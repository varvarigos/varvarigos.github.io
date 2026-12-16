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
    sync();
})();
