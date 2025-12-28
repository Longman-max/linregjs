# linregjs

Linear Regression implementations in JavaScript.

linregjs is a minimal, from-scratch implementation of linear regression built with TensorFlow.js, designed to run entirely in the browser. It exposes the core mechanics of learning — weights, bias, loss, and gradient descent — without high-level abstractions.

> ⚠️ **Note:** This is a toy project meant for learning and demonstration purposes. Do not use for production.

## Features
- Explicit model definition (y = wx + b)
- Explicit mean squared error loss
- Manual training loop with gradient descent
- Browser-based visualization
- No `model.fit`
- No Layers API

## Running the Project
Open `index.html` in any modern browser. No build step required.

## Why linregjs
Most machine learning libraries hide the learning process behind abstractions.  
linregjs is built to make that process visible.

This project is useful if you want to:
- Understand gradient descent beyond theory
- See how trainable variables evolve during learning
- Visualize linear regression directly in the browser
- Build intuition before moving to higher-level models
