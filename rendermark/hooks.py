"""Rendering-Aware JavaScript injection hooks for HTML/SVG/JS animations.

These hooks are injected BEFORE page scripts execute (via Playwright add_init_script).
They require zero manual rewriting of the target animation's business logic:
  1. Virtual-Clock Hook: intercepts performance.now(), Date.now(), requestAnimationFrame(),
     Web Animations API, and SVG SMIL timelines so the renderer drives exact timestamps.
  2. Universal Compositor Luminance DC Hook: applies an exact sRGB linear micro-shift
     (SVG feComponentTransfer) at the viewport compositor level. Covers solid CSS,
     CSS gradients, SVG fills, opaque HTML5 2D <canvas>, and WebGL with zero spatial
     noise, crisp vector edges, and O(1) per-frame cost.
"""

VIRTUAL_CLOCK_INIT_JS = r"""
(() => {
  let virtualNow = 0;
  const baseDateEpoch = 1700000000000;
  let rafIdCounter = 1;
  const rafQueue = new Map();

  // Preserve original timers for internal coordination if needed
  const origPerfNow = performance.now.bind(performance);

  // Override performance.now and Date.now deterministically
  Object.defineProperty(performance, 'now', {
    configurable: true,
    value: () => virtualNow,
  });
  Date.now = () => Math.floor(baseDateEpoch + virtualNow);

  window.requestAnimationFrame = (cb) => {
    const id = rafIdCounter++;
    rafQueue.set(id, cb);
    return id;
  };
  window.cancelAnimationFrame = (id) => {
    rafQueue.delete(id);
  };

  let savedRootFilter = null;

  function restoreCompositorShift() {
    if (savedRootFilter === null) return;
    const root = document.documentElement;
    if (root) {
      if (savedRootFilter.value) {
        root.style.setProperty('filter', savedRootFilter.value, savedRootFilter.priority);
      } else {
        root.style.removeProperty('filter');
      }
    }
    savedRootFilter = null;
  }

  function ensureCh2FilterSvg() {
    let svg = document.getElementById('__rm_ch2_svg');
    if (svg) return svg;
    const root = document.documentElement;
    if (!root) return null;
    const ns = 'http://www.w3.org/2000/svg';
    svg = document.createElementNS(ns, 'svg');
    svg.id = '__rm_ch2_svg';
    svg.setAttribute('aria-hidden', 'true');
    svg.style.cssText = 'position:fixed;width:0;height:0;overflow:hidden;pointer-events:none;';
    svg.innerHTML =
      '<defs>' +
      '<filter id="__rm_ch2_filter" color-interpolation-filters="sRGB">' +
      '<feComponentTransfer>' +
      '<feFuncR type="linear" slope="1" intercept="0"/>' +
      '<feFuncG type="linear" slope="1" intercept="0"/>' +
      '<feFuncB type="linear" slope="1" intercept="0"/>' +
      '</feComponentTransfer>' +
      '</filter>' +
      '</defs>';
    root.appendChild(svg);
    return svg;
  }

  function applyCompositorLuminanceShift(delta) {
    const root = document.documentElement;
    if (!root) return;
    const svg = ensureCh2FilterSvg();
    if (!svg) return;

    // Exact sRGB linear intercept per channel: C' = clamp(C + dC/255, 0, 1).
    // Accepts either a scalar deltaY (v1/v2 backward-compatible luminance shift)
    // or a 3-element array [dR, dG, dB] (v3 3-axis Y/Cb/Cr compositor shift).
    // Preserves flat interiors (zero spatial grain), sharp vector edges, and
    // works uniformly across CSS backgrounds, gradients, SVG, 2D Canvas, and WebGL.
    const rgb = Array.isArray(delta) ? delta : [delta, delta, delta];
    const tags = ['feFuncR', 'feFuncG', 'feFuncB'];
    for (let i = 0; i < 3; i++) {
      const fn = svg.querySelector(tags[i]);
      if (fn) fn.setAttribute('intercept', (rgb[i] / 255.0).toFixed(8));
    }

    const existingVal = root.style.getPropertyValue('filter');
    const existingPrio = root.style.getPropertyPriority('filter');
    const computedFilter = getComputedStyle(root).filter;
    savedRootFilter = { value: existingVal, priority: existingPrio };

    const nextFilter =
      computedFilter && computedFilter !== 'none'
        ? `${computedFilter} url(#__rm_ch2_filter)`
        : 'url(#__rm_ch2_filter)';
    root.style.setProperty('filter', nextFilter, 'important');
  }

  window.__rmSetFrame = (tMs, delta) => {
    restoreCompositorShift();
    virtualNow = tMs;

    // Pause and seek Web Animations / CSS Animations deterministically
    if (document.getAnimations) {
      for (const anim of document.getAnimations()) {
        try {
          if (anim.playState !== 'paused') anim.pause();
          anim.currentTime = tMs;
        } catch (e) {}
      }
    }

    // Seek SVG SMIL animations if any exist
    for (const svg of document.querySelectorAll('svg')) {
      if (svg.id === '__rm_ch2_svg') continue;
      try {
        if (typeof svg.pauseAnimations === 'function') svg.pauseAnimations();
        if (typeof svg.setCurrentTime === 'function') svg.setCurrentTime(tMs / 1000.0);
      } catch (e) {}
    }

    // Run queued requestAnimationFrame callbacks for this tick
    const pending = Array.from(rafQueue.entries());
    rafQueue.clear();
    for (const [, cb] of pending) {
      try {
        cb(tMs);
      } catch (e) {}
    }

    // Optional explicit hook if a shot implements window.renderAt(tSec)
    if (typeof window.renderAt === 'function') {
      try {
        window.renderAt(tMs / 1000.0);
      } catch (e) {}
    }

    const hasShift = Array.isArray(delta)
      ? (delta[0] !== 0 || delta[1] !== 0 || delta[2] !== 0)
      : (delta !== 0);
    if (hasShift) applyCompositorLuminanceShift(delta);
  };
})();
"""
