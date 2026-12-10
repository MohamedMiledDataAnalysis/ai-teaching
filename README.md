# How AI Really Works

An interactive course on artificial intelligence for absolute beginners, built as a single-file R Shiny app.

The app teaches how AI works with animated diagrams, real-life examples and the mathematics shown at each stage. The reader moves sliders, presses Play and edits code, and sees the result at once.

## What the app contains

| Section | Subject |
|---|---|
| Start · Map of AI | Artificial intelligence, machine learning, deep learning and generative AI as four nested circles, with examples from nine settings and a guided tour |
| 1 · The one idea | The learning loop: data, prediction, loss, update |
| 2 · A model | A model is a formula with adjustable numbers (linear regression) |
| 3 · Learning | Gradient descent and the learning rate |
| 4 · Deciding | Logistic regression: one artificial neuron |
| 5 · Neural networks | Several neurons, trained by backpropagation |
| 6 · Generalising | Training error, test error, underfitting and overfitting |
| 7 · Language models | Predicting the next word, and temperature |
| 8 · AI agents | A model in a loop, with tools and memory, and a live code panel |
| 9 · RAG | Retrieval-augmented generation, and a live code panel |
| 10 · Myth or fact? | Nine statements to judge |

Each of Lessons 1 to 10 ends with a summary.

## How to run it

1. Install R, version 4.0 or later.
2. In R, install the three packages:

   ```r
   install.packages(c("shiny", "ggplot2", "bslib"))
   ```

3. Download `app.R` and run:

   ```r
   shiny::runApp("app.R")
   ```

The app opens in your web browser.

## Requirements

- R 4.0 or later.
- shiny 1.6 or later, ggplot2 3.4 or later, bslib 0.3 or later. The app checks these three packages when it starts and says which one to update.
- An internet connection, for the formulas. They are drawn by MathJax, which the browser downloads. Without a connection the lessons work and the formulas appear as raw symbols.

The app was tested with R 4.3.3, shiny 1.8.0, ggplot2 3.4.4 and bslib 0.6.1.

## The code panels and their switch

Lessons 8 and 9 each show the complete code of the system they teach, with its result. One line near the top of `app.R` sets how these panels work:

```r
FREE_CODE_EDITORS <- FALSE
```

- `FALSE` is the safe setting and the one in this repository. The reader chooses a change from a list. The changed lines appear in colour and the result updates. No text typed by a reader is ever run. Use this setting for an app published online.
- `TRUE` turns the panels into free editors: the reader types any R code and the app runs it. Use it on your own computer only. Never publish the app with `TRUE`: every visitor could run code on the server.

## The app calls no language model

It runs offline, apart from the formulas. In Lesson 8 the agent's "brain" is a set of five hand-written rules, and in Lesson 9 the final answer is written by a rule that copies the best passage. Both stand-ins are stated on screen. The loop, the tools, the memory, the vectors and the similarity scores are real code.

## Tests

Two workflows run on GitHub each time `app.R` changes:

- `Test the app in a browser` opens every section in a real browser, with the current versions of R and of the packages, and fails if a chart, a control or a formula does not work. It also sends hostile input to check that nothing sent by a visitor is run.
- `Write manifest.json` records the R packages the app uses, for publishing on Posit Connect Cloud.

## Data

All data in the app is fictional and generated inside the app.

## Licence

- The code in this repository is released under the MIT licence: see `LICENSE`.
- The written material (the lesson texts inside the app, this README and any guide) is © 2026 Mohamed Miled. All rights reserved.

## Author

Mohamed Miled
