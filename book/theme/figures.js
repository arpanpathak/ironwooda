// Ironwooda Companion Book Interactive Helpers:
// 1. Inlines SVG figures and section diagrams so CSS custom properties adapt live to all 5 themes
//    (light, rust, coal, navy, ayu), with static dark-image fallback when opened over file://.
// 2. Injects domain-accurate Material Design SVG icons into h2 headings.
// 3. Auto-links GPU and systems acronyms in prose to glossary.html with tooltips.
(function () {
  var DARK_THEMES = ['coal', 'navy', 'ayu'];
  var svgCounter = 0;

  // Maps light plate hex attributes to theme-adaptive CSS variables for all 5 mdBook themes.
  var PLATE_FILL_MAP = {
    '#FAFBFD': 'var(--svg-paper)',
    '#FFFFFF': 'var(--svg-card)',
    '#1E293B': 'var(--svg-ink)',
    '#526071': 'var(--svg-muted)',
    '#D8E0EA': 'var(--svg-hair)',
    '#EAF2FE': 'var(--svg-blue-bg)',
    '#1D5FB8': 'var(--svg-blue-fg)',
    '#E4F6F4': 'var(--svg-teal-bg)',
    '#0E7268': 'var(--svg-teal-fg)',
    '#FDF3DF': 'var(--svg-amber-bg)',
    '#9E5A08': 'var(--svg-amber-fg)',
    '#F0ECFE': 'var(--svg-purple-bg)',
    '#5E3FC2': 'var(--svg-purple-fg)',
    '#FCECE9': 'var(--svg-red-bg)',
    '#B83526': 'var(--svg-red-fg)',
    '#E6F5EC': 'var(--svg-green-bg)',
    '#18763C': 'var(--svg-green-fg)'
  };

  var PLATE_STROKE_MAP = {
    '#D8E0EA': 'var(--svg-hair)',
    '#EDF1F7': 'var(--svg-grid)',
    '#526071': 'var(--svg-muted)',
    '#1D5FB8': 'var(--svg-blue-fg)',
    '#0E7268': 'var(--svg-teal-fg)',
    '#9E5A08': 'var(--svg-amber-fg)',
    '#5E3FC2': 'var(--svg-purple-fg)',
    '#B83526': 'var(--svg-red-fg)',
    '#18763C': 'var(--svg-green-fg)'
  };

  function isDark() {
    var classes = document.documentElement.classList;
    return DARK_THEMES.some(function (name) { return classes.contains(name); });
  }

  function isPrintPage() {
    return /print\.html$/i.test(window.location.pathname) ||
      (window.matchMedia && window.matchMedia('print').matches);
  }

  function fallbackSwapImages(forceLight) {
    var dark = !forceLight && !isPrintPage() && isDark();
    document.querySelectorAll('img[src*="figures/"]').forEach(function (img) {
      var current = img.getAttribute('src');
      var light = current.replace('figures/dark/', 'figures/');
      var wanted = dark ? light.replace('figures/', 'figures/dark/') : light;
      if (wanted !== current) img.setAttribute('src', wanted);
    });
    document.querySelectorAll('img[src*="art/"]').forEach(function (img) {
      var current = img.getAttribute('src');
      if (current.indexOf('plate') === -1) return;
      var light = current.replace('art/dark/', 'art/');
      var wanted = dark ? light.replace('art/', 'art/dark/') : light;
      if (wanted !== current) img.setAttribute('src', wanted);
    });
  }

  function namespaceSvgIds(svgEl, prefix) {
    var ids = {};
    svgEl.querySelectorAll('[id]').forEach(function (el) {
      var oldId = el.getAttribute('id');
      var newId = prefix + '-' + oldId;
      ids[oldId] = newId;
      el.setAttribute('id', newId);
    });
    var keys = Object.keys(ids);
    if (!keys.length) return;
    svgEl.querySelectorAll('*').forEach(function (el) {
      for (var i = 0; i < el.attributes.length; i++) {
        var attr = el.attributes[i];
        if (attr.value && attr.value.indexOf('url(#') !== -1) {
          var updated = attr.value.replace(/url\(#([^)]+)\)/g, function (match, id) {
            return ids[id] ? 'url(#' + ids[id] + ')' : match;
          });
          if (updated !== attr.value) el.setAttribute(attr.name, updated);
        }
      }
    });
  }

  function adaptPlateAttributes(svgEl) {
    svgEl.querySelectorAll('*').forEach(function (el) {
      var fill = el.getAttribute('fill');
      if (fill) {
        var mappedFill = PLATE_FILL_MAP[fill.toUpperCase()];
        if (mappedFill) el.setAttribute('fill', mappedFill);
      }
      var stroke = el.getAttribute('stroke');
      if (stroke) {
        var mappedStroke = PLATE_STROKE_MAP[stroke.toUpperCase()];
        if (mappedStroke) el.setAttribute('stroke', mappedStroke);
      }
    });
  }

  function inlineAdaptiveSvgs() {
    if (window.location.protocol === 'file:' || typeof window.fetch !== 'function') {
      fallbackSwapImages(false);
      return;
    }

    var targets = Array.prototype.slice.call(
      document.querySelectorAll('img[src*="figures/"], img.plate[src*="art/"]')
    );

    targets.forEach(function (img) {
      if (img.dataset.iwInlining) return;
      img.dataset.iwInlining = '1';

      var rawSrc = img.getAttribute('src') || '';
      var lightSrc = rawSrc.replace('figures/dark/', 'figures/').replace('art/dark/', 'art/');
      var isPlate = img.classList.contains('plate') || lightSrc.indexOf('plate') !== -1;

      fetch(lightSrc)
        .then(function (res) {
          if (!res.ok) throw new Error('HTTP ' + res.status);
          return res.text();
        })
        .then(function (svgText) {
          var doc = new DOMParser().parseFromString(svgText, 'image/svg+xml');
          var svgEl = doc.documentElement;
          if (!svgEl || svgEl.tagName.toLowerCase() !== 'svg') return;

          svgCounter += 1;
          namespaceSvgIds(svgEl, 'iw' + svgCounter);

          // Remove unscoped inline <style> so SVG classes (.note, .card, text) never leak to host HTML.
          svgEl.querySelectorAll('style').forEach(function (st) {
            if (st.parentNode) st.parentNode.removeChild(st);
          });

          svgEl.classList.add('iw-svg');
          if (isPlate) {
            svgEl.classList.add('plate', 'iw-plate');
            adaptPlateAttributes(svgEl);
          } else {
            svgEl.classList.add('iw-figure');
          }

          if (!svgEl.getAttribute('aria-label') && img.getAttribute('alt')) {
            svgEl.setAttribute('aria-label', img.getAttribute('alt'));
          }
          svgEl.setAttribute('role', 'img');
          svgEl.removeAttribute('width');
          svgEl.removeAttribute('height');

          if (img.parentNode) {
            img.parentNode.replaceChild(svgEl, img);
          }
        })
        .catch(function () {
          fallbackSwapImages(false);
        });
    });
  }

  var GLOSSARY = {
    'ABI': ['term-abi', 'Application Binary Interface: exact byte layout, register convention, and ioctl struct contract.'],
    'AXI4': ['term-axi4', 'Advanced eXtensible Interface 4: ARM on-chip coherent memory bus linking CPU, GPU, and LPDDR4.'],
    'BO': ['term-bo', 'Buffer Object: GEM-managed physical memory allocation dual-mapped for CPU and GPU access.'],
    'CMOS': ['term-cmos', 'Complementary Metal-Oxide-Semiconductor: transistor logic family governing dynamic switching power.'],
    'CPU': ['term-cpu', 'Central Processing Unit: latency-optimized processor executing host control and sequential code.'],
    'DMA': ['term-dma', 'Direct Memory Access: hardware engine transferring bytes between devices and DRAM without CPU copies.'],
    'DRAM': ['term-dram', 'Dynamic Random-Access Memory: main off-chip memory (~60 to 100 ns access latency).'],
    'DRM': ['term-drm', 'Direct Rendering Manager: Linux kernel subsystem managing GPU memory, scheduling, and render nodes.'],
    'DVFS': ['term-dvfs', 'Dynamic Voltage and Frequency Scaling: adjusts supply voltage and clock rate with workload demand.'],
    'EL0': ['term-el0', 'Exception Level 0: ARM64 unprivileged user space where application binaries execute.'],
    'EL1': ['term-el1', 'Exception Level 1: ARM64 privileged kernel mode executing Linux and DRM drivers.'],
    'FD-SOI': ['term-fd-soi', 'Fully Depleted Silicon-on-Insulator: low-leakage 22 nm transistor process used by RK3566.'],
    'FFI': ['term-ffi', 'Foreign Function Interface: calling C or Objective-C system libraries directly from Rust.'],
    'FMA': ['term-fma', 'Fused Multiply-Add: computes (a * b) + c with a single rounding step in one ALU pipeline cycle.'],
    'FP16': ['term-fp16', 'IEEE 754 binary16 half-precision float (2 bytes): halves memory traffic and doubles ALU rate on Mali/Metal.'],
    'FP32': ['term-fp32', 'IEEE 754 binary32 single-precision float (4 bytes): standard scientific computing format.'],
    'GBM': ['term-gbm', 'Generic Buffer Management: Mesa library attaching headless GPU surfaces to Linux DRM render nodes.'],
    'GEM': ['term-gem', 'Graphics Execution Manager: Linux DRM memory allocator issuing Buffer Object handles and fences.'],
    'GEMM': ['term-gemm', 'General Matrix Multiplication: dense matrix product C = alpha * A * B + beta * C.'],
    'GIC': ['term-gic', 'Generic Interrupt Controller: ARM64 hardware controller routing GPU completion IRQs to CPU cores.'],
    'GLES': ['term-gles', 'OpenGL ES: cross-vendor embedded graphics and compute API supported by mainline Linux Mesa drivers.'],
    'GLSL': ['term-glsl', 'OpenGL Shading Language: C-like compute shader language compiled by Mesa to native GPU ISA.'],
    'GPIO': ['term-gpio', 'General-Purpose Input/Output: programmable 3.3 V digital pins on the expansion header.'],
    'GPU': ['term-gpu', 'Graphics Processing Unit: throughput-oriented parallel processor executing lockstep warps.'],
    'I2C': ['term-i2c', 'Inter-Integrated Circuit: two-wire control bus linking the RK3566 SoC to the RK809 PMIC.'],
    'IRQ': ['term-irq', 'Interrupt Request: asynchronous hardware completion signal raised by the GPU Job Manager.'],
    'ISA': ['term-isa', 'Instruction Set Architecture: hardware machine-code contract (Bifrost v7, Valhall, ARM64, x86-64).'],
    'LDO': ['term-ldo', 'Low-Dropout Regulator: linear voltage regulator powering low-noise I/O and analog rails.'],
    'LPDDR4': ['term-lpddr4', 'Low-Power Double Data Rate 4: energy-efficient unified DRAM shared by CPU and GPU on RK3566.'],
    'MMIO': ['term-mmio', 'Memory-Mapped Input/Output: GPU control registers accessed through physical address writes.'],
    'MMU': ['term-mmu', 'Memory Management Unit: hardware translator mapping virtual addresses to physical DRAM frames.'],
    'MSL': ['term-msl', 'Metal Shading Language: C++14-derived compute language compiled natively by Apple Metal.'],
    'PCIe': ['term-pcie', 'Peripheral Component Interconnect Express: serial expansion bus used by discrete GPUs.'],
    'PMIC': ['term-pmic', 'Power Management Integrated Circuit: multi-rail buck/LDO chip (RK809) supplying board voltages.'],
    'PMU': ['term-pmu', 'Power Management Unit: on-die hardware sequencer controlling shader-core power islands.'],
    'RAII': ['term-raii', 'Resource Acquisition Is Initialization: binds GPU buffer and context cleanup to Rust Drop.'],
    'SAXPY': ['term-saxpy', 'Single-Precision A*X Plus Y: canonical memory-bandwidth-bound vector kernel.'],
    'SIMD': ['term-simd', 'Single Instruction, Multiple Data: vector hardware applying one opcode across multiple lanes.'],
    'SIMT': ['term-simt', 'Single Instruction, Multiple Threads: GPU execution model grouping threads into lockstep warps.'],
    'SoC': ['term-soc', 'System-on-Chip: single silicon die integrating CPU cores, GPU cores, MMU, and memory controller.'],
    'SRAM': ['term-sram', 'Static Random-Access Memory: fast on-chip cache and shared workgroup memory.'],
    'SSBO': ['term-ssbo', 'Shader Storage Buffer Object: read/write GPU storage buffer bound to numbered kernel slots.'],
    'TTL': ['term-ttl', 'Transistor-Transistor Logic: single-ended digital voltage signaling standard (3.3 V on RK3566).'],
    'UART': ['term-uart', 'Universal Asynchronous Receiver-Transmitter: serial console interface for kernel diagnostics.'],
    'UMA': ['term-uma', 'Unified Memory Architecture: shared physical DRAM pool accessed by both CPU and GPU without PCIe copies.'],
    'VA': ['term-va', 'Virtual Address: logical address translated by either the CPU MMU or Mali GPU MMU.'],
    'VRAM': ['term-vram', 'Video Random-Access Memory: private physical DRAM soldered onto a discrete graphics card.']
  };

  function initGlossaryLinks() {
    var path = window.location.pathname || '';
    if (/\/(glossary|cover)\.html$/.test(path)) return;
    var main = document.querySelector('.content main');
    if (!main) return;

    var keys = Object.keys(GLOSSARY).sort(function (a, b) { return b.length - a.length; });
    var escaped = keys.map(function (k) { return k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); });
    var re = new RegExp('(^|[^A-Za-z0-9_])(' + escaped.join('|') + ')(?=$|[^A-Za-z0-9_])', 'g');
    var SKIP_TAGS = { A: 1, PRE: 1, SCRIPT: 1, STYLE: 1, H1: 1, H2: 1, H3: 1, H4: 1, H5: 1, H6: 1, BUTTON: 1, SVG: 1 };

    function makeLink(term) {
      var info = GLOSSARY[term];
      var a = document.createElement('a');
      a.className = 'md-abbr-link';
      a.href = 'glossary.html#' + info[0];
      a.title = info[1];
      a.textContent = term;
      return a;
    }

    function linkTextNode(tNode) {
      var str = tNode.nodeValue;
      re.lastIndex = 0;
      if (!re.test(str)) return;
      re.lastIndex = 0;
      var frag = document.createDocumentFragment();
      var lastIdx = 0;
      var m;
      while ((m = re.exec(str)) !== null) {
        var prefix = m[1];
        var term = m[2];
        var termStart = m.index + prefix.length;
        if (termStart > lastIdx) {
          frag.appendChild(document.createTextNode(str.slice(lastIdx, termStart)));
        }
        frag.appendChild(makeLink(term));
        lastIdx = termStart + term.length;
      }
      if (lastIdx < str.length) {
        frag.appendChild(document.createTextNode(str.slice(lastIdx)));
      }
      tNode.parentNode.replaceChild(frag, tNode);
    }

    var walker = document.createTreeWalker(main, NodeFilter.SHOW_TEXT, null, false);
    var textNodes = [];
    var node;
    while ((node = walker.nextNode())) {
      if (!node.nodeValue || !node.nodeValue.trim()) continue;
      var parent = node.parentElement;
      if (!parent) continue;
      var skip = false;
      var cur = parent;
      while (cur && cur !== main) {
        var tag = (cur.tagName || '').toUpperCase();
        if (SKIP_TAGS[tag] || tag === 'CODE' || cur.namespaceURI === 'http://www.w3.org/2000/svg') {
          skip = true;
          break;
        }
        cur = cur.parentElement;
      }
      if (!skip) textNodes.push(node);
    }
    textNodes.forEach(linkTextNode);
  }

  var ICONS = {
    bolt: '<path d="M11 21h-1l1-7H7.5c-.58 0-.57-.32-.38-.66.19-.34.05-.08.07-.12C8.48 10.94 10.42 7.54 13 3h1l-1 7h3.5c.49 0 .56.33.47.51l-.07.15C12.96 17.55 11 21 11 21z"/>',
    chip: '<path d="M9 2v2H7a2 2 0 0 0-2 2v2H3v2h2v4H3v2h2v2a2 2 0 0 0 2 2h2v2h2v-2h2v2h2v-2h2a2 2 0 0 0 2-2v-2h2v-2h-2v-4h2V8h-2V6a2 2 0 0 0-2-2h-2V2h-2v2h-2V2H9zm0 6h6v8H9V8z"/>',
    grid: '<path d="M3 3v8h8V3H3zm6 6H5V5h4v4zm-6 4v8h8v-8H3zm6 6H5v-4h4v4zm4-16v8h8V3h-8zm6 6h-4V5h4v4zm-6 4v8h8v-8h-8zm6 6h-4v-4h4v4z"/>',
    layers: '<path d="M11.99 18.54l-7.37-5.73L3 14.07l9 7 9-7-1.63-1.27-7.38 5.74zM12 16l7.36-5.73L21 9l-9-7-9 7 1.63 1.27L12 16z"/>',
    terminal: '<path d="M20 4H4a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h16c1.1 0 2-.9 2-2V6a2 2 0 0 0-2-2zm0 14H4V8h16v10zm-2-1h-6v-2h6v2zM7.5 17l-1.41-1.41L8.67 13l-2.59-2.59L7.5 9l4 4-4 4z"/>',
    speed: '<path d="M20.38 8.57l-1.23 1.85a8 8 0 0 1-.22 7.58H5.07A8 8 0 0 1 15.58 6.85l1.85-1.23A10 10 0 0 0 3.35 19a2 2 0 0 0 1.72 1h13.85a2 2 0 0 0 1.74-1 10 10 0 0 0-.27-10.44zm-9.79 6.84a2 2 0 0 0 2.83 0l5.66-8.49-8.49 5.66a2 2 0 0 0 0 2.83z"/>',
    lock: '<path d="M18 8h-1V6c0-2.76-2.24-5-5-5S7 3.24 7 6v2H6c-1.1 0-2 .9-2 2v10c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2V10c0-1.1-.9-2-2-2zm-6 9c-1.1 0-2-.9-2-2s.9-2 2-2 2 .9 2 2-.9 2-2 2zm3.1-9H8.9V6c0-1.71 1.39-3.1 3.1-3.1 1.71 0 3.1 1.39 3.1 3.1v2z"/>',
    code: '<path d="M9.4 16.6L4.8 12l4.6-4.6L8 6l-6 6 6 6 1.4-1.4zm5.2 0l4.6-4.6-4.6-4.6L16 6l6 6-6 6-1.4-1.4z"/>',
    memory: '<path d="M3 5v14h18V5H3zm4 12H5v-4h2v4zm0-6H5V7h2v4zm6 6H9v-4h4v4zm0-6H9V7h4v4zm6 6h-4v-4h4v4zm0-6h-4V7h4v4z"/>'
  };

  function pickIcon(headingText) {
    var t = (headingText || '').toLowerCase();
    if (/power|rail|voltage|pin|dvfs|electric|wake/.test(t)) return ICONS.bolt;
    if (/grid|warp|block|thread|tile|register|matrix|gemm|f16/.test(t)) return ICONS.grid;
    if (/memory|unified|uma|mmu|coalesc|cache|bandwidth|roofline/.test(t)) return ICONS.memory;
    if (/ioctl|drm|panfrost|descriptor|job|watchdog|fault|bring-up/.test(t)) return ICONS.terminal;
    if (/bench|speedup|throughput|latency|scaling|comparison|profile/.test(t)) return ICONS.speed;
    if (/safety|raii|invariant|teardown|error/.test(t)) return ICONS.lock;
    if (/api|dsl|macro|functional|abstraction|pipe|ergonomic|ffi|metal|backend/.test(t)) return ICONS.code;
    if (/layer|module|architecture|stack|boundary/.test(t)) return ICONS.layers;
    return ICONS.chip;
  }

  function initSectionIcons() {
    var path = window.location.pathname || '';
    if (/\/(cover|glossary)\.html$/.test(path)) return;
    var main = document.querySelector('.content main');
    if (!main) return;
    main.querySelectorAll('h2').forEach(function (h) {
      if (h.querySelector('.md-sec-icon')) return;
      var span = document.createElement('span');
      span.className = 'md-sec-icon';
      span.setAttribute('aria-hidden', 'true');
      span.innerHTML = '<svg viewBox="0 0 24 24">' + pickIcon(h.textContent) + '</svg>';
      h.insertBefore(span, h.firstChild);
    });
  }

  function initAll() {
    inlineAdaptiveSvgs();
    initSectionIcons();
    initGlossaryLinks();
    var themeList = document.getElementById('mdbook-theme-list');
    if (themeList) {
      themeList.addEventListener('click', function () {
        requestAnimationFrame(function () { fallbackSwapImages(false); });
      });
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initAll);
  } else {
    initAll();
  }

  new MutationObserver(function () { fallbackSwapImages(false); })
    .observe(document.documentElement, { attributes: true, attributeFilter: ['class', 'data-theme'] });
  window.addEventListener('pageshow', function () { fallbackSwapImages(false); });
  window.addEventListener('beforeprint', function () { fallbackSwapImages(true); });
  window.addEventListener('afterprint', function () { fallbackSwapImages(false); });
})();
