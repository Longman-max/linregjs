// Canvas setup
const canvas = document.getElementById("chart");
const ctx = canvas.getContext("2d");
const info = document.getElementById("info");

// Use internal canvas dimensions to match drawing coordinates
canvas.width = canvas.offsetWidth;
canvas.height = canvas.offsetHeight;

const WIDTH = canvas.width;
const HEIGHT = canvas.height;

// Data storage
let points = [];

// Core ML parameters
let w, b;
const optimizer = tf.train.sgd(0.01);
let isTraining = false;

// Initialize model
function initModel() {
  if (w) w.dispose();
  if (b) b.dispose();
  w = tf.variable(tf.scalar(Math.random()));
  b = tf.variable(tf.scalar(Math.random()));
}
initModel();

// Prediction
function predict(x) {
  return x.mul(w).add(b);
}

// Loss
function loss(pred, labels) {
  return pred.sub(labels).square().mean();
}

// Training loop
async function train(epochs = 300) {
  if (isTraining) return;

  if (points.length < 2) {
    alert("Add at least 2 points");
    return;
  }

  isTraining = true;
  const trainBtn = document.getElementById("train");
  trainBtn.disabled = true;
  trainBtn.innerText = "Training...";

  const xs = tf.tensor1d(points.map((p) => p.x));
  const ys = tf.tensor1d(points.map((p) => p.y));

  try {
    for (let i = 0; i < epochs; i++) {
      if (!isTraining) break; // Allow cancellation

      optimizer.minimize(() => {
        const preds = predict(xs);
        return loss(preds, ys);
      });

      if (i % 20 === 0) {
        draw();
        await tf.nextFrame();
      }
    }
  } finally {
    isTraining = false;
    trainBtn.disabled = false;
    trainBtn.innerText = "Train Model";
    xs.dispose();
    ys.dispose();
  }
}

// Draw points & line
function draw() {
  ctx.clearRect(0, 0, WIDTH, HEIGHT);

  // Draw points
  ctx.fillStyle = "#22c55e";
  points.forEach((p) => {
    ctx.beginPath();
    ctx.arc(scaleX(p.x), scaleY(p.y), 6, 0, Math.PI * 2);
    ctx.fill();
  });

  // Draw regression line
  if (points.length > 1) {
    const x1 = 0;
    const x2 = 10;
    const y1 = w.dataSync()[0] * x1 + b.dataSync()[0];
    const y2 = w.dataSync()[0] * x2 + b.dataSync()[0];

    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(scaleX(x1), scaleY(y1));
    ctx.lineTo(scaleX(x2), scaleY(y2));
    ctx.stroke();
  }

  info.innerText = `w = ${w.dataSync()[0].toFixed(2)}, b = ${b
    .dataSync()[0]
    .toFixed(2)}`;
}

// Scaling helpers
function scaleX(x) {
  return (x / 10) * WIDTH;
}

function scaleY(y) {
  return HEIGHT - (y / 10) * HEIGHT;
}

// Mouse interaction (fixed for responsive canvas)
canvas.addEventListener("click", (e) => {
  const rect = canvas.getBoundingClientRect();
  const scaleXFactor = WIDTH / rect.width;
  const scaleYFactor = HEIGHT / rect.height;

  const x = (((e.clientX - rect.left) * scaleXFactor) / WIDTH) * 10;
  const y = ((HEIGHT - (e.clientY - rect.top) * scaleYFactor) / HEIGHT) * 10;

  points.push({ x, y });
  draw();
});

// Buttons
document.getElementById("train").onclick = () => train();
document.getElementById("reset").onclick = () => {
  isTraining = false; // Stop any active training
  points = [];
  initModel();
  draw();
};

// Initial draw
draw();
