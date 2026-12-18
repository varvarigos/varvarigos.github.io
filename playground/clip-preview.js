// Preview for the video demo: four photos played as a clip, with the scores
// CLIP ViT-B/32 actually gave each one for these four labels ("a photo of {label}").
(function () {
    var fig = document.querySelector("[data-clip-preview]");
    if (!fig) return;
    var SCORES = [            // a dog, a concert, a person in a canoe, a laptop on a desk
        [0.964, 0.008, 0.027, 0.001],   // look/1025.jpg
        [0.013, 0.960, 0.023, 0.005],   // look/453.jpg
        [0.003, 0.003, 0.993, 0.000],   // look/1011.jpg
        [0.000, 0.000, 0.002, 0.997],   // look/2.jpg
    ];
    var frames = fig.querySelectorAll(".pv-frame");
    var rows = fig.querySelectorAll(".pv-row");
    var now = fig.querySelector(".pv-now");
    var strip = fig.querySelector(".pv-strip");
    var colors = Array.prototype.map.call(rows, function (r) { return r.style.getPropertyValue("--c"); });
    var labels = Array.prototype.map.call(rows, function (r) { return r.querySelector("span").textContent; });
    var i = 0;

    function show(k) {
        var s = SCORES[k], best = s.indexOf(Math.max.apply(null, s));
        frames.forEach(function (f, j) { f.classList.toggle("on", j === k); });
        // update the scores halfway through the crossfade, so label and photo change together
        setTimeout(function () { update(s, best); }, k === 0 && !strip.children.length ? 0 : 350);
    }

    function update(s, best) {
        rows.forEach(function (r, j) {
            r.querySelector("i").style.transform = "scaleX(" + Math.max(s[j], 0.02) + ")";
            r.querySelector("b").textContent = Math.round(s[j] * 100) + "%";
            r.classList.toggle("best", j === best);
        });
        now.textContent = labels[best] + " \u00b7 " + Math.round(s[best] * 100) + "%";
        now.style.setProperty("--c", colors[best]);
        var seg = document.createElement("span");
        seg.style.background = colors[best];
        strip.appendChild(seg);
        while (strip.children.length > 12) strip.removeChild(strip.firstChild);
    }

    show(0);
    if (window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    var timer = null;
    function start() { if (!timer) timer = setInterval(function () { i = (i + 1) % SCORES.length; show(i); }, 2200); }
    function stop() { clearInterval(timer); timer = null; }
    // only play while the preview is on screen and the tab is visible
    var visible = true;
    if ("IntersectionObserver" in window) {
        new IntersectionObserver(function (e) { visible = e[0].isIntersecting; visible && !document.hidden ? start() : stop(); }).observe(fig);
    } else start();
    document.addEventListener("visibilitychange", function () { visible && !document.hidden ? start() : stop(); });
})();
