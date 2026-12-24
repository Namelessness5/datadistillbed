// Spearman's rho is the Pearson correlation of the ranks. Assign the
// average rank to tied scores, as in the paper's case studies.
function ranks(scores) {
  const sorted = [...scores].sort((a, b) => b - a);
  return scores.map(score => 1 + (sorted.indexOf(score) + sorted.lastIndexOf(score)) / 2);
}

function spearman(a, b) {
  const mean = (a.length + 1) / 2;
  const dot = (x, y) => x.reduce((sum, rank, i) => sum + (rank - mean) * (y[i] - mean), 0);
  return dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b));
}

// Only the connecting lines and their endpoints move. Reuse the same
// timing for the illustration and comparisons of measured rankings.
function animateOrder(render, immediate = false) {
  if (immediate || matchMedia("(prefers-reduced-motion: reduce)").matches) {
    render(1);
    return;
  }
  const start = performance.now();
  let frame;
  function tween(now) {
    const t = 1 - (1 - Math.min(1, Math.max(0, now - start) / 210)) ** 3;
    render(t);
    if (t < 1) frame = requestAnimationFrame(tween);
  }
  frame = requestAnimationFrame(tween);
  return () => cancelAnimationFrame(frame);
}

// In Figure 1b, each candidate keeps its identity as its position changes.
function rankingExample(panel) {
  const board = panel.querySelector(".candidates");
  const lines = board.querySelector("svg");
  const fixed = [1, 2, 3, 4];
  const example = [3, 1, 4, 2];
  const label = id => `<span><i>h</i><sub>${id}</sub></span>`;
  const hint = panel.querySelector("#hint");
  const instructions = hint.textContent;
  const status = panel.querySelector("#example-status");
  let order = example;
  let positions = fixed.map(id => order.indexOf(id));
  let picked = null;
  let drag = null;
  let stopAnimation;

  const items = fixed.map((id, i) => {
    const left = document.createElement("span");
    left.className = "candidate";
    left.innerHTML = label(id);
    left.style.transform = `translateY(${i * 100}%)`;
    left.setAttribute("aria-hidden", "true");
    board.append(left);

    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    lines.append(path);
    const right = document.createElement("button");
    right.type = "button";
    right.className = "candidate";
    right.innerHTML = label(id);
    right.setAttribute("aria-describedby", "directions");
    right.addEventListener("click", event => {
      if (event.detail && moved) return;
      if (picked && picked !== id) {
        const swapped = order.map(value => value === picked ? id : value === id ? picked : value);
        commit(swapped);
      } else {
        choose(picked === id ? null : id);
      }
    });
    right.addEventListener("keydown", event => {
      if (drag || !["ArrowUp", "ArrowDown"].includes(event.key)) return;
      event.preventDefault();
      const target = order.indexOf(id) + (event.key === "ArrowUp" ? -1 : 1);
      if (target >= 0 && target < order.length) commit(move(order, id, target));
    });
    right.addEventListener("pointerdown", event => {
      if (drag || event.button !== 0 || !event.isPrimary) return;
      moved = false;
      drag = {id, pointer: event.pointerId, y: event.clientY, initial: order};
      right.setPointerCapture(event.pointerId);
    });
    // A quick flick can suppress the next tap even with touch-action: none.
    right.addEventListener("touchmove", event => {
      if (drag && event.touches.length === 1 && event.cancelable) event.preventDefault();
    }, {passive: false});
    return {id, left, right, path};
  });

  function choose(id) {
    picked = id;
    for (const item of items) {
      const active = id === item.id;
      item.right.setAttribute("aria-pressed", active);
      for (const node of [item.left, item.right, item.path]) node.classList.toggle("selected", active);
      if (active) lines.append(item.path);
    }
    hint.textContent = id ? "Select another to swap" : instructions;
  }

  function draw(rows) {
    positions = rows;
    items.forEach(({right, path}, i) => {
      right.style.transform = `translateY(${100 * rows[i]}%)`;
      const from = i + .5, to = rows[i] + .5;
      path.setAttribute("d", `M0 ${from} C45 ${from} 55 ${to} 100 ${to}`);
    });
  }

  function update(next) {
    order = next;
    const correlation = spearman(fixed, order);
    const rho = correlation.toFixed(2).replace("-", "−");
    panel.querySelector("#rho").textContent = rho;
    panel.querySelector(".scale").style.setProperty("--position", (1 + correlation) * 50 + "%");
    panel.querySelector("#winner").innerHTML = label(1) + " → " + label(order[0]);
    for (const {right, id} of items) {
      right.setAttribute("aria-label", `h${id}, distilled rank ${order.indexOf(id) + 1} of 4`);
    }
    status.textContent = `Distilled order h${order.join(", h")}. Spearman’s rho ${rho}. Top choice h${order[0]}.`;
  }

  function commit(next) {
    choose(null);
    update(next);
    // Match the tab order to the visible order after a swap or drop.
    const focused = document.activeElement;
    for (const id of order) board.append(items[id - 1].right);
    if (board.contains(focused)) focused.focus({preventScroll: true});

    stopAnimation?.();
    const start = positions, target = fixed.map(id => order.indexOf(id));
    stopAnimation = animateOrder(t => {
      draw(target.map((y, i) => start[i] + (y - start[i]) * t));
    }, panel.hidden);
  }

  function move(initial, id, rank) {
    const next = initial.filter(value => value !== id);
    next.splice(rank, 0, id);
    return next;
  }

  let moved = false;
  board.addEventListener("pointermove", event => {
    if (event.pointerId !== drag?.pointer) return;
    const {id, initial} = drag;
    const dy = event.clientY - drag.y;
    if (!moved && Math.abs(dy) < 4) return;
    if (!moved) {
      moved = true;
      stopAnimation?.();
      choose(id);
      hint.textContent = "Release to set the rank";
    }
    const row = initial.indexOf(id) + dy * 4 / board.getBoundingClientRect().height;
    const position = Math.min(3, Math.max(0, row));
    if (order.indexOf(id) !== Math.round(position)) update(move(initial, id, Math.round(position)));
    draw(fixed.map(value => value === id ? position : order.indexOf(value)));
  });
  function release(cancel) {
    const initial = drag.initial;
    drag = null;
    if (moved) commit(cancel ? initial : order);
  }
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
    board.addEventListener(type, event => {
      if (event.pointerId === drag?.pointer) release(type !== "pointerup");
    });
  }
  panel.addEventListener("keydown", event => {
    if (event.key === "Escape") {
      if (drag) release(true);
      choose(null);
    }
  });
  panel.querySelector("#align").addEventListener("click", () => commit(fixed));
  panel.querySelector("#reset").addEventListener("click", () => commit(example));
  commit(example);
  panel.hidden = false;
}

rankingExample(document.querySelector(".example"));
