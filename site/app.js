// Runs the guessing game and draws the results.
// The model and X-rays come from data/, which train.ipynb creates.
const SIZE = 224;
const GRID = 7;
const $ = (id) => document.getElementById(id);

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = 1;

let samples = [];
let model = null; // a promise for the loaded model
let current = 0;
let score = { you: 0, model: 0, done: 0 };
let film = null; // the X-ray's brightness values, 0 to 1

const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const percent = (part, whole) => `${((100 * part) / whole).toFixed(1)}%`;

function say(text) {
  $("message").textContent = text;
  $("message").hidden = !text;
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error(`Couldn't load ${url}`));
    image.src = url;
  });
}

// ---------- The model ----------

async function runModel(pixels) {
  const session = await model;
  const input = new ort.Tensor("float32", pixels, [1, 1, SIZE, SIZE]);
  const output = await session.run({ xray: input });
  return {
    chance: 1 / (1 + Math.exp(-output.score.data[0])), // turns the score into 0 to 1
    heatmap: output.heatmap.data,
  };
}

function drawHeatmap(heatmap, saidSick) {
  // Show the areas that pushed toward the answer the model gave
  const push = Array.from(heatmap, (v) => Math.max(0, saidSick ? v : -v));
  const most = Math.max(...push) || 1;
  const small = new OffscreenCanvas(GRID, GRID);
  const pen = small.getContext("2d");
  const image = pen.createImageData(GRID, GRID);
  const color = saidSick ? [255, 150, 40] : [60, 190, 220];
  push.forEach((v, i) => image.data.set([...color, 255 * (v / most) ** 1.5], i * 4));
  pen.putImageData(image, 0, 0);

  const heat = $("heat").getContext("2d");
  heat.clearRect(0, 0, SIZE, SIZE);
  heat.imageSmoothingQuality = "high";
  heat.drawImage(small, 0, 0, SIZE, SIZE);
}

// ---------- The game ----------

async function showXray() {
  $("result").hidden = true;
  $("guess").hidden = true;
  $("heat").classList.remove("show");
  $("lightbox").classList.remove("on");

  try {
    const image = await loadImage(`data/${samples[current].file}`);
    const pen = $("film").getContext("2d", { willReadFrequently: true });
    pen.drawImage(image, 0, 0, SIZE, SIZE);
    const rgba = pen.getImageData(0, 0, SIZE, SIZE).data;
    film = Float32Array.from({ length: SIZE * SIZE }, (_, i) => rgba[i * 4] / 255);
  } catch {
    say("This X-ray didn't load. Check your connection and refresh the page.");
    return;
  }
  say("");
  $("lightbox").classList.add("on");
  $("guess").hidden = false;
}

async function answer(guess) {
  const truth = samples[current].label;
  const names = ["normal", "pneumonia"];
  $("guess").hidden = true;
  $("needle").style.left = "50%";
  $("reading").hidden = false;
  $("toggle").hidden = true;
  $("next").disabled = true;
  $("says").textContent = "The model is looking. The first one takes a few seconds.";
  $("verdict").textContent = `${guess === truth ? "You got it." : "Not this time."} This one is ${names[truth]}.`;
  $("result").hidden = false;
  $("verdict").focus({ preventScroll: true });

  score.done++;
  if (guess === truth) score.you++;

  try {
    const { chance, heatmap } = await runModel(film);
    const saidSick = chance >= 0.5;
    const sure = Math.round(100 * (saidSick ? chance : 1 - chance));
    const sureText = sure > 99 ? "over 99%" : `${sure}%`;
    const right = Number(saidSick) === truth;
    if (right) score.model++;
    $("needle").style.left = `${100 * chance}%`;
    $("says").textContent = `The model said ${names[Number(saidSick)]}, ${sureText} sure. It was ${right ? "right" : "wrong"}.`;
    drawHeatmap(heatmap, saidSick);
    $("heat").classList.add("show");
    $("toggle").textContent = "Hide heatmap";
    $("toggle").setAttribute("aria-pressed", "true");
    $("toggle").hidden = false;
  } catch (error) {
    console.error(error);
    $("says").textContent = "The model didn't load, so this one only counts for you. Refresh the page to try again.";
  }

  $("score").hidden = false;
  $("you").textContent = score.you;
  $("model").textContent = score.model;
  $("round").textContent = `${score.done}/${samples.length}`;
  $("next").textContent = current + 1 < samples.length ? "Next X-ray" : "See who won";
  $("next").disabled = false;
}

function finish() {
  const gap = score.you - score.model;
  const winner = gap > 0 ? "You beat the model." : gap < 0 ? "The model won this time." : "It's a tie.";
  $("verdict").textContent = `${winner} You got ${score.you} and it got ${score.model} out of ${samples.length}.`;
  $("reading").hidden = true;
  $("toggle").hidden = true;
  $("next").textContent = "Play again";
  $("verdict").focus({ preventScroll: true });
}

function next() {
  current++;
  if (current === samples.length) return finish();
  if (current > samples.length) {
    current = 0;
    score = { you: 0, model: 0, done: 0 };
    $("score").hidden = true;
  }
  showXray();
}

// ---------- The results ----------

function drawDots(id, kind, right, wrong) {
  for (let i = 0; i < right + wrong; i++) {
    const dot = document.createElement("i");
    dot.className = `dot ${kind}${i < right ? "" : " miss"}`;
    $(id).append(dot);
  }
}

function showResults({ tp, fn, tn, fp, auc }) {
  const sick = tp + fn;
  const well = tn + fp;
  const all = sick + well;
  $("headline").textContent = `It caught ${tp} of ${sick} pneumonia cases and missed ${fn}`;
  $("summary").textContent =
    `That's from ${all} test X-rays it had never seen. It got ${percent(tp + tn, all)} right overall. ` +
    `Always answering "pneumonia" would get ${percent(sick, all)}, so that's the number to beat. Its AUC is ${auc.toFixed(3)}, where 0.5 is guessing and 1 is perfect.`;
  $("sick-label").textContent = `${sick} X-rays with pneumonia: ${fn} missed`;
  $("well-label").textContent = `${well} normal X-rays: ${plural(fp, "false alarm", "false alarms")}`;
  drawDots("sick", "sick", tp, fn);
  drawDots("well", "well", tn, fp);
  $("results").hidden = false;
}

// ---------- Start ----------

async function start() {
  const response = await fetch("data/results.json").catch(() => null);
  if (!response?.ok) {
    say("The model is still being trained. The X-rays go up here when it's ready.");
    return;
  }
  const results = await response.json();
  samples = results.samples;
  showResults(results);
  model = ort.InferenceSession.create("data/model.onnx"); // loads while you look at the first X-ray
  model.catch(() => {}); // answer() deals with a failed load
  showXray();
}

document.querySelectorAll("[data-guess]").forEach((button) => {
  button.addEventListener("click", () => answer(Number(button.dataset.guess)));
});
$("next").addEventListener("click", next);
$("toggle").addEventListener("click", () => {
  const showing = $("heat").classList.toggle("show");
  $("toggle").textContent = showing ? "Hide heatmap" : "Show heatmap";
  $("toggle").setAttribute("aria-pressed", String(showing));
});
start();
