const select = (selector) => document.querySelector(selector);
const all = (selector) => document.querySelectorAll(selector);

// Menu and in-page navigation
const nav = select("#nav");
const menu = select("#menu");
function toggleMenu(open) {
  nav.classList.toggle("open", open);
  menu.setAttribute("aria-expanded", open);
}
menu.addEventListener("click", () => {
  toggleMenu(!nav.classList.contains("open"));
  if (nav.classList.contains("open")) nav.querySelector("a").focus({preventScroll: true});
});
document.addEventListener("click", event => {
  if (!menu.contains(event.target)) toggleMenu(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && nav.classList.contains("open")) {
    toggleMenu(false);
    menu.focus();
  }
});
document.addEventListener("focusin", event => {
  if (!event.target.closest(".masthead")) toggleMenu(false);
});

const links = Array.from(nav.querySelectorAll("a"));
const masthead = select(".nav-inner");
function markSection() {
  const current = links.filter(link => select(link.hash).getBoundingClientRect().top < 150).pop();
  const distance = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
  const bottom = window.scrollY >= distance - 2;
  masthead.style.setProperty("--progress", Math.max(0, Math.min(1, window.scrollY / distance)));
  for (const link of links) {
    if (bottom ? link === links.at(-1) : link === current) {
      if (!link.hasAttribute("aria-current")) link.setAttribute("aria-current", "location");
    }
    else link.removeAttribute("aria-current");
  }
}
window.addEventListener("scroll", markSection, { passive: true });
new ResizeObserver(markSection).observe(document.body);
markSection();

// Highlight the corresponding affiliation without interrupting the byline.
for (const author of all(".authors span")) {
  const number = parseInt(author.querySelector("sup").textContent, 10);
  const school = select(".schools").children[number - 1];
  const mark = active => {
    author.classList.toggle("related", active);
    school.classList.toggle("related", active);
  };
  for (const node of [school, author]) {
    node.addEventListener("pointerenter", () => mark(true));
    node.addEventListener("pointerleave", () => mark(false));
  }
  author.addEventListener("focusin", () => mark(true));
  author.addEventListener("focusout", () => mark(false));
}

// Use the canonical project URL when sharing a preview or an anchored section.
let hideToast;
async function copyText(text, success) {
  try {
    await navigator.clipboard.writeText(text);
    const toast = select("#toast");
    toast.textContent = success;
    toast.classList.add("visible");
    clearTimeout(hideToast);
    hideToast = setTimeout(() => toast.classList.remove("visible"), 2400);
  } catch {
    window.prompt("Select and copy the text below", text);
  }
}
select("#share").addEventListener("click", async () => {
  const url = select('link[rel="canonical"]').href;
  if (navigator.share) {
    try {
      await navigator.share({title: document.title, url});
      return;
    } catch (error) {
      if (error.name === "AbortError") return;
    }
  }
  await copyText(url, "Project link copied");
});
select("#copy-bib").addEventListener("click", () => copyText(select("#bibtex").textContent, "BibTeX copied"));

// Place each dot at its measured correlation. Separate overlapping dots vertically.
const position = rho => (rho + .5) / 1.5;
const series = ["hpo", "nas"];
const ipcButtons = [...all(".switch button")];
let budget = ipcButtons.length - 1;
const tooltip = select(".tooltip");
const distribution = select(".distribution");
const comparison = select("#methods");
const methodNames = [...new Set(correlations.map(d => d.method))];
let pinned = null;

function arrange(values, width, spacing) {
  const placed = [];
  for (const {value, index} of values) {
    const x = position(value) * width;
    const near = placed.filter(point => Math.abs(point.x - x) < spacing);
    const offsets = [0];
    for (const other of near) {
      const dy = Math.sqrt(spacing ** 2 - (other.x - x) ** 2);
      offsets.push(other.y + dy, other.y - dy);
    }
    offsets.sort((a, b) => Math.abs(a) - Math.abs(b));
    const y = offsets.find(y => near.every(p => Math.hypot(p.x - x, p.y - y) >= spacing - .01));
    placed.push({x, y, index});
  }
  return placed;
}

for (const type of series) {
  const plot = select("#" + type + " .swarm");
  correlations.forEach(({dataset, method}, index) => {
    const dot = document.createElement("span");
    dot.className = "point";
    dot.dataset.pair = index;
    dot.dataset.method = method;
    dot.classList.toggle("hollow", dataset === "CIFAR-100");
    dot.addEventListener("click", () => pinMethod(pinned === method ? null : method));
    plot.append(dot);
  });
}

function renderDots() {
  if (!distribution.clientWidth) return;
  inspectDot(null);
  const groups = series.map(type => {
    const plot = select("#" + type + " .swarm");
    const values = correlations.map((entry, index) => ({value: entry[type][budget], index}));
    values.sort((a, b) => a.value - b.value);
    const mid = values.length / 2;
    const median = (values[mid - 1].value + values[mid].value) / 2;
    return {type, plot, values, median, height: plot.clientHeight};
  });

  // Use one dot size for both search spaces, even when a cluster is very dense.
  const width = distribution.clientWidth;
  let spacing = Math.min(13, Math.max(9, width / 34));
  while (true) {
    for (const group of groups) group.points = arrange(group.values, width, spacing);
    const fits = groups.every(({points, height}) =>
      points.every(p => 2 * Math.abs(p.y) + spacing <= height - 10));
    if (fits || spacing <= 3) break;
    spacing -= .5;
  }

  distribution.style.setProperty("--size", (spacing - 1.35) + "px");
  for (const {type, plot, median, points} of groups) {
    select("#" + type + " b").textContent = median.toFixed(2);
    plot.querySelector(".marker").style.left = 100 * position(median) + "%";
    const dots = plot.querySelectorAll(".point");
    for (const {x, y, index} of points) {
      dots[index].style.left = x + "px";
      dots[index].style.top = "calc(50% + " + y + "px)";
    }
  }
  const count = ipcButtons[budget].textContent;
  const medians = groups.map(group => group.median.toFixed(2));
  select("#medians").textContent = "Median rank correlations at " + count +
    (count === "1" ? " image" : " images") + " per class. Hyperparameters " +
    medians[0] + ", architectures " + medians[1] + ".";
}

// A table row and four points refer to the same method. Track that method
// across budgets, with temporary previews on hover or keyboard focus.
const methodRows = methodNames.map(name => {
  const row = select(".plot tbody").insertRow();
  row.dataset.method = name;
  row.innerHTML = `<th scope="row"><button type="button" aria-pressed="false">${name}</button></th>`;
  correlations.forEach((entry, i) => {
    if (entry.method !== name) return;
    for (const type of series) {
      const cell = row.insertCell();
      cell.dataset.pair = i;
      cell.dataset.series = type;
    }
  });
  row.addEventListener("pointermove", event => {
    if (event.pointerType !== "touch" && !row.classList.contains("active")) highlight(name);
  });
  row.addEventListener("pointerleave", () => highlight(pinned));
  row.addEventListener("focusin", () => highlight(name));
  row.addEventListener("focusout", () => highlight(pinned));
  row.addEventListener("click", () => pinMethod(pinned === name ? null : name));
  return row;
});

function highlight(name, pair) {
  distribution.classList.toggle("inspecting", !!name);
  for (const dot of all(".point")) {
    dot.classList.toggle("active", pair != null ? dot.dataset.pair === pair : dot.dataset.method === name);
  }
  for (const row of methodRows) {
    row.classList.toggle("active", row.dataset.method === name);
    for (const cell of row.querySelectorAll("td")) {
      cell.classList.toggle("paired", cell.dataset.pair === pair);
    }
  }
}

const clearMethod = select("#unpin");
function showValues() {
  const readout = select("#method-values");
  readout.replaceChildren();
  if (!pinned) return;
  const results = correlations.filter(data => data.method === pinned);
  for (const type of series) {
    const line = document.createElement("span");
    line.className = type;
    line.textContent = type.toUpperCase();
    for (const result of results) {
      const value = document.createElement("span");
      value.innerHTML = `<span class="sr-only">${result.dataset} </span>${result[type][budget].toFixed(3)}`;
      line.append(value);
    }
    readout.append(line);
  }
}
function pinMethod(name) {
  pinned = name;
  for (const row of methodRows) {
    row.querySelector("button").setAttribute("aria-pressed", row.dataset.method === pinned);
  }
  clearMethod.hidden = !name;
  select(".explorer figcaption span").hidden = !!name;
  if (name) {
    clearMethod.textContent = name + " ×";
    clearMethod.setAttribute("aria-label", "Clear selection of " + name);
  }
  showValues();
  highlight(pinned);
}
clearMethod.addEventListener("click", () => {
  pinMethod(null);
  ipcButtons[budget].focus({preventScroll: true});
});

function setBudget(index) {
  budget = index;
  ipcButtons.forEach((button, i) => button.setAttribute("aria-pressed", i === budget));
  for (const cell of all(".plot td")) {
    const {pair, series} = cell.dataset;
    cell.textContent = correlations[pair][series][budget].toFixed(3);
  }
  renderDots();
  showValues();
  markColumn();
}
ipcButtons.forEach((button, index) => button.addEventListener("click", () => setBudget(index)));

// The worked example and the table both lead to the same comparison.
function openMethods(index) {
  comparison.open = true;
  setBudget(index);
  ipcButtons[index].focus({preventScroll: true});
  comparison.scrollIntoView({block: "start"});
}
const mtt = select("#mtt");
mtt.href = "?ipc=50&method=MTT#methods";
mtt.addEventListener("click", event => {
  if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
  event.preventDefault();
  pinMethod("MTT");
  openMethods(ipcButtons.findIndex(button => button.textContent === "50"));
});

const columns = [...all(".medians thead th")].slice(1).map((heading, index) => {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = heading.textContent;
  button.title = "Compare all methods at " + button.textContent;
  button.setAttribute("aria-controls", comparison.id);
  heading.replaceChildren(button);
  button.addEventListener("click", () => openMethods(index));
  return button;
});
function markColumn() {
  columns.forEach((button, i) => {
    const active = comparison.open && i === budget;
    button.setAttribute("aria-expanded", active);
    for (const row of select(".medians").rows) row.cells[i + 1].classList.toggle("active", active);
  });
}
comparison.addEventListener("toggle", markColumn);
setBudget(budget);
new ResizeObserver(renderDots).observe(distribution);

function inspectDot(dot) {
  tooltip.hidden = !dot;
  if (!dot) return highlight(pinned);
  const pair = dot.dataset.pair;
  const data = correlations[pair];
  highlight(data.method, pair);
  const type = dot.closest(".series").id;
  tooltip.textContent = data.method + " · " + data.dataset + " · " + data[type][budget].toFixed(3);
  const box = dot.getBoundingClientRect();
  const parent = distribution.getBoundingClientRect();
  const limit = tooltip.offsetWidth / 2;
  const center = Math.min(parent.width - limit, Math.max(limit, box.left + box.width / 2 - parent.left));
  tooltip.style.left = center + "px";
  tooltip.style.top = box.top - parent.top - 8 + "px";
}
distribution.addEventListener("pointerover", event => inspectDot(event.target.closest(".point")));
distribution.addEventListener("pointerleave", () => inspectDot(null));

// Rank the two sets of ImageNet runs independently. Connect matching configurations.
const protocols = all("[data-labels]");
const choices = all(".choices button");
const method = select("#method");
const rankings = select(".rankings");
const layerNorm = select("#layer-norm");
let stopStudy;
function renderStudy() {
  stopStudy?.();
  const choice = select('.choices [aria-pressed="true"]');
  const data = studies[choice.dataset.study];
  const roadmap = choice.dataset.study === "convnext";
  select("#ln-control").hidden = !roadmap;
  const n = roadmap && !layerNorm.checked ? data.labels.length - 1 : data.labels.length;
  const full = data.full.slice(0, n);
  const protocol = select('[data-labels][aria-pressed="true"]').dataset.labels;
  const distilled = data[protocol][method.value].slice(0, n);
  const rho = spearman(ranks(full), ranks(distilled)).toFixed(2).replace("-", "−");
  select("#study-stat b").textContent = rho;
  select("#rank-protocol").value = protocol;
  const order = scores => scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const left = order(full);
  const right = order(distilled);
  const rightRanks = ranks(distilled);
  const percent = rank => (rank + .5) * 100 / left.length;
  const previous = rankings.classList.contains("roadmap") === roadmap ? rankings.children : [];
  const before = new Map(Array.from(previous, node => [node.dataset.label, node]));
  rankings.classList.toggle("roadmap", roadmap);
  rankings.classList.toggle("changed", left[0] !== right[0]);
  const rows = left.map((i, rank) => {
    const other = right.indexOf(i);
    const y1 = percent(rank);
    const y2 = percent(other);
    const old = before.get(data.labels[i]);
    const start1 = old ? parseFloat(old.style.getPropertyValue("--left")) : y1;
    const start2 = old ? parseFloat(old.style.getPropertyValue("--right")) : y2;
    const row = document.createElement("div");
    row.className = "rank-row";
    row.dataset.label = data.labels[i];
    // Some hard-label runs are only 0.004 percentage points apart.
    const precision = protocol === "hard" ? 3 : 2;
    row.innerHTML = `
      <span class="sr-only">${data.labels[i]}, full data rank ${rank + 1}, ${full[i]}%, distilled rank ${rightRanks[i]}, ${distilled[i]}%.</span>
      <span aria-hidden="true" class="left">${data.labels[i]} <b>${full[i].toFixed(2)}%</b></span>
      <svg aria-hidden="true" viewBox="0 0 100 100" preserveAspectRatio="none">
        <path vector-effect="non-scaling-stroke"/>
      </svg>
      <span aria-hidden="true" class="right"><b>${distilled[i].toFixed(precision)}%</b> ${data.labels[i]}</span>`;
    const path = row.querySelector("path");
    function draw(t) {
      const a = start1 + (y1 - start1) * t, b = start2 + (y2 - start2) * t;
      row.style.setProperty("--left", a + "%");
      row.style.setProperty("--right", b + "%");
      path.setAttribute("d", `M0 ${a} C40 ${a} 60 ${b} 100 ${b}`);
      if (!old) row.style.opacity = t;
    }
    return {row, draw};
  });
  rankings.replaceChildren(...rows.map(item => item.row));
  const draw = t => rows.forEach(item => item.draw(t));
  draw(0);
  stopStudy = animateOrder(draw, !before.size || !rankings.clientWidth);
}
for (const button of choices) button.addEventListener("click", () => {
  for (const choice of choices) choice.setAttribute("aria-pressed", choice === button);
  renderStudy();
});
for (const button of protocols) button.addEventListener("click", () => {
  for (const option of protocols) {
    option.setAttribute("aria-pressed", option === button);
    document.getElementById(option.dataset.labels).hidden = option !== button;
  }
  renderStudy();
});
method.addEventListener("change", renderStudy);
select("#rank-protocol").addEventListener("change", event => {
  const option = [...protocols].find(button => button.dataset.labels === event.target.value);
  option.click();
});
layerNorm.addEventListener("change", renderStudy);
renderStudy();

// Copy a reproducible view without changing the reader's browsing history.
// Query parameters and a regular fragment also work on static GitHub Pages.
const rankComparison = select("#rank-comparison");
function viewURL(section) {
  const url = new URL(select('link[rel="canonical"]').href);
  url.hash = section.id;
  if (section === comparison) {
    url.searchParams.set("ipc", ipcButtons[budget].textContent);
    if (pinned) url.searchParams.set("method", pinned);
  } else {
    const study = select('[data-study][aria-pressed="true"]').dataset.study;
    url.searchParams.set("study", study);
    url.searchParams.set("method", method.value);
    url.searchParams.set("labels", select('[data-labels][aria-pressed="true"]').dataset.labels);
    if (study === "convnext" && !layerNorm.checked) url.searchParams.set("ln", "0");
  }
  return url.href;
}
for (const button of all(".copy-view")) {
  button.addEventListener("click", () => copyText(viewURL(button.closest("details")), "View link copied"));
}
function restoreView() {
  const params = new URLSearchParams(location.search);
  const name = params.get("method");
  if (location.hash === "#methods") {
    const index = ipcButtons.findIndex(button => button.textContent === params.get("ipc"));
    if (index !== -1) setBudget(index);
    if (methodNames.includes(name)) pinMethod(name);
    comparison.open = true;
  } else if (location.hash === "#rank-comparison") {
    if ([...method.options].some(option => option.value === name)) method.value = name;
    layerNorm.checked = params.get("ln") !== "0";
    const study = [...choices].find(button => button.dataset.study === params.get("study"));
    const protocol = [...protocols].find(button => button.dataset.labels === params.get("labels"));
    (study || choices[0]).click();
    (protocol || protocols[0]).click();
    rankComparison.open = true;
  }
}
restoreView();

// Stack panels on small screens. Each window shows part of the same SVG.
// Coordinates refer to a figure 890 units wide. Each row specifies
// [source x, source y, width, height, destination x, destination y].
function stackPanels(selector, width, height, windows) {
  for (const link of all(selector)) {
    const source = link.querySelector("img");
    const stack = document.createElement("span");
    stack.className = "panels";
    stack.setAttribute("aria-hidden", "true");
    stack.style.aspectRatio = width + " / " + height;
    for (const [x, y, w, h, left, top] of windows) {
      const part = document.createElement("span");
      part.style.left = 100 * left / width + "%";
      part.style.top = 100 * top / height + "%";
      part.style.width = 100 * w / width + "%";
      part.style.height = 100 * h / height + "%";
      const img = source.cloneNode();
      img.alt = "";
      img.style.width = 100 * 890 / w + "%";
      img.style.left = -100 * x / w + "%";
      img.style.top = -100 * y / h + "%";
      part.append(img);
      stack.append(part);
    }
    link.append(stack);
    link.classList.add("stacked");
  }
}

function mobileFigures() {
  stackPanels("#overview .zoom", 456, 1107, [
    [498, 0, 387, 29, 34, 0],
    [0, 37, 442, 275, 0, 45], [459, 37, 431, 27, 12, 340],
    [0, 327, 449, 202, 0, 686], [454, 327, 436, 202, 7, 905],
  ]);
  stackPanels("#budgets .zoom", 470, 624, [
    [0, 0, 466, 40, 2, 0], [467, 0, 423, 40, 24, 42],
    [0, 55, 463, 237, 5, 97],
    [0, 55, 25, 237, 5, 351], [463, 55, 427, 237, 43, 351],
    [245, 297, 465, 26, 3, 598],
  ]);
  // Repeat the shared method labels beside the heatmap when stacking (a) and (b).
  stackPanels("#recipes .zoom", 374, 949, [
    [0, 0, 367, 301, 3, 0],
    [0, 65, 63, 185, 27, 389], [369, 0, 256, 301, 89, 324],
    [644, 0, 246, 301, 64, 648],
  ]);
  stackPanels("#results .zoom", 452, 600, [
    [0, 0, 445, 276, 0, 0], [452, 0, 438, 276, 14, 296],
    [351, 289, 188, 26, 132, 574],
  ]);
  stackPanels("#case-studies .zoom", 520, 748, [
    [33, 0, 370, 21, 75, 0], [414, 0, 441, 21, 40, 30],
    [0, 29, 520, 338, 0, 69], [537, 29, 353, 324, 84, 424],
  ]);
  stackPanels("#search .zoom", 363, 788, [
    [0, 3, 362, 242, 0, 0], [362, 3, 349, 242, 14, 255],
    [743, 3, 147, 242, 108, 508],
    [198, 255, 225, 22, 69, 748], [430, 255, 260, 22, 52, 768],
  ]);
  stackPanels("#screening .zoom", 495, 704, [
    [0, 0, 495, 40, 0, 0], [500, 0, 383, 40, 56, 41],
    [0, 44, 383, 299, 56, 96], [408, 44, 482, 289, 6, 415],
  ]);
}
const compact = matchMedia("(max-width: 680px)");
if (compact.matches) mobileFigures();
else compact.addEventListener("change", mobileFigures, {once: true});

// Without dialog support, each link opens the original vector figure.
const viewer = select("#viewer");
const frame = select(".view-image");
const large = frame.querySelector("img");
const magnify = select("#magnify");
function setZoom(zoom, x = 0.5, y = 0.5) {
  frame.classList.toggle("zoomed", zoom);
  magnify.textContent = zoom ? "Fit" : "Zoom in";
  frame.scrollLeft = x * frame.scrollWidth - frame.clientWidth / 2;
  frame.scrollTop = y * frame.scrollHeight - frame.clientHeight / 2;
}
if (viewer.showModal) {
  for (const link of all(".zoom")) {
    link.addEventListener("click", event => {
      if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
      event.preventDefault();
      select("#view-title").textContent = link.closest("figure").querySelector("figcaption a").textContent.slice(0, -1);
      select("#source").href = link.href;
      large.alt = link.querySelector("img").alt;
      large.src = link.href;
      viewer.showModal();
      setZoom(false);
    });
  }
  magnify.addEventListener("click", () => setZoom(!frame.classList.contains("zoomed")));
  large.addEventListener("click", event => {
    setZoom(!frame.classList.contains("zoomed"), event.offsetX / large.width, event.offsetY / large.height);
  });
  select("#close").addEventListener("click", () => viewer.close());
  viewer.addEventListener("click", event => {
    if (event.target === viewer) viewer.close();
  });
}
