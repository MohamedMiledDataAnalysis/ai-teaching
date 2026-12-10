# =============================================================================
#  How AI Really Works - an interactive course for absolute beginners
#  Single-file R Shiny app.  Run with:  shiny::runApp("app.R")
#  Needs R 4.0 or later, and the packages shiny (1.6 or later), ggplot2 (3.4 or later)
#  and bslib (0.3 or later):  install.packages(c("shiny", "ggplot2", "bslib"))
#  The formulas are drawn by MathJax, which needs an internet connection.
#  The code panels of Lessons 8 and 9 have two settings: see FREE_CODE_EDITORS below.
#  All data in this app is fictional and generated inside the app.
# =============================================================================

# Check the packages before anything else, with a message that says what to do.
local({
  need <- c(shiny = "1.6.0", ggplot2 = "3.4.0", bslib = "0.3.0")
  for (pkg in names(need)) {
    if (!requireNamespace(pkg, quietly = TRUE))
      stop(sprintf("This app needs the package '%s'. Install it with: install.packages(\"%s\")", pkg, pkg), call. = FALSE)
    if (utils::packageVersion(pkg) < need[[pkg]])
      stop(sprintf("This app needs '%s' version %s or later. You have %s. Update it with: install.packages(\"%s\")",
                   pkg, need[[pkg]], as.character(utils::packageVersion(pkg)), pkg), call. = FALSE)
  }
})

library(shiny)
library(ggplot2)

# ----------------------------------------------------------------------------
# The switch for the two code panels (Lessons 8 and 9)
#   FALSE  the safe setting, for an app published online. The reader chooses a change
#          from a list. No text typed by a reader is ever run.
#   TRUE   only on your own computer. The reader types any R code and the app runs it.
#          Never publish the app with TRUE: every visitor could run code on the server.
# ----------------------------------------------------------------------------
FREE_CODE_EDITORS <- FALSE

# Values that arrive from the browser are checked before use:
# a number is kept inside the range of its slider, a choice inside its list.
num_in <- function(x, lo, hi, default) {
  x <- tryCatch(suppressWarnings(as.numeric(x)[1]), error = function(e) NA_real_)
  if (length(x) != 1 || is.na(x)) default else min(max(x, lo), hi)
}
pick_in <- function(x, choices, default = choices[1]) if (is.character(x) && length(x) == 1 && x %in% choices) x else default

BLUE   <- "#2a78d6"
ORANGE <- "#e8743b"
GREY   <- "#6b7280"
theme_set(theme_minimal(base_size = 14) +
            theme(plot.title = element_text(face = "bold", size = 14),
                  legend.position = "bottom"))

sigmoid <- function(z) 1 / (1 + exp(-z))

# ----------------------------------------------------------------------------
# Data for lessons 2 and 3: floor area and price of flats (fictional)
# ----------------------------------------------------------------------------
set.seed(11)
house <- data.frame(size = round(runif(30, 30, 150)))
house$price <- round(50 + 4.2 * house$size + rnorm(30, 0, 35))
house$xs <- as.numeric(scale(house$size))          # standardised size (lesson 3)
best_raw <- coef(lm(price ~ size, house))          # best b and w in raw units
best_std <- coef(lm(price ~ xs, house))            # best b and w, standardised

mse_raw <- function(w, b) mean((w * house$size + b - house$price)^2)
mse_std <- function(w, b) mean((w * house$xs + b - house$price)^2)
grad_std <- function(w, b) {
  e <- w * house$xs + b - house$price
  c(w = 2 * mean(e * house$xs), b = 2 * mean(e))
}
gd_path <- function(w0, b0, eta, steps = 40) {
  out <- data.frame(step = 0:steps, w = NA_real_, b = NA_real_,
                    gw = NA_real_, gb = NA_real_, loss = NA_real_)
  w <- w0; b <- b0
  for (i in 0:steps) {
    g <- grad_std(w, b)
    out[i + 1, 2:6] <- c(w, b, g["w"], g["b"], mse_std(w, b))
    w <- w - eta * g["w"]; b <- b - eta * g["b"]
  }
  out
}
surf <- expand.grid(w = seq(best_std[2] - 220, best_std[2] + 220, length.out = 45),
                    b = seq(best_std[1] - 220, best_std[1] + 220, length.out = 45))
surf$loss <- mapply(mse_std, surf$w, surf$b)

# ----------------------------------------------------------------------------
# Data for lesson 4: spam filter (fictional)
# ----------------------------------------------------------------------------
set.seed(4)
spam <- rbind(
  data.frame(links = pmax(0, rnorm(45, 1.6, 1.3)), caps = pmax(0, rnorm(45, 6, 3.5)),  y = 0),
  data.frame(links = pmax(0, rnorm(45, 5.2, 1.9)), caps = pmax(0, rnorm(45, 15, 5.5)), y = 1))
spam_fit <- suppressWarnings(coef(glm(y ~ links + caps, binomial, spam)))
spam_grid <- expand.grid(links = seq(0, 10, length.out = 60), caps = seq(0, 30, length.out = 60))

# ----------------------------------------------------------------------------
# Lesson 5: a small neural network written from scratch
# ----------------------------------------------------------------------------
make_nn_data <- function(kind, n = 220, seed = 1) {
  set.seed(seed)
  if (kind == "ring") {
    x1 <- runif(n, -1.3, 1.3); x2 <- runif(n, -1.3, 1.3)
    y <- as.numeric(sqrt(x1^2 + x2^2) < 0.75)
  } else if (kind == "xor") {
    x1 <- runif(n, -1.3, 1.3); x2 <- runif(n, -1.3, 1.3)
    y <- as.numeric(x1 * x2 > 0)
  } else {                                   # two interleaved crescents
    t <- runif(n, 0, pi); y <- rep(c(0, 1), length.out = n)
    x1 <- ifelse(y == 0, cos(t), 1 - cos(t)) - 0.5 + rnorm(n, 0, 0.12)
    x2 <- ifelse(y == 0, sin(t), 0.5 - sin(t)) - 0.25 + rnorm(n, 0, 0.12)
    x1 <- x1 * 0.85; x2 <- x2 * 1.2
  }
  data.frame(x1 = x1, x2 = x2, y = y)
}

nn_forward <- function(p, X) {
  Z1 <- sweep(X %*% t(p$W1), 2, p$b1, "+")
  A1 <- tanh(Z1)
  list(A1 = A1, p = sigmoid(as.numeric(A1 %*% p$W2 + p$b2)))
}

train_nn <- function(d, H, lr = 0.8, epochs = 4000, frames = 60, seed = 1) {
  set.seed(seed)
  X <- as.matrix(d[, c("x1", "x2")]); y <- d$y; n <- nrow(X)
  p <- list(W1 = matrix(rnorm(H * 2, 0, 1), H, 2), b1 = rnorm(H, 0, 0.5),
            W2 = rnorm(H, 0, 0.5), b2 = 0)
  snap_at <- round(epochs * ((0:frames) / frames)^2)   # dense early, sparse late
  snaps <- vector("list", frames + 1); loss <- numeric(frames + 1)
  for (e in 0:epochs) {
    f <- nn_forward(p, X)
    if (e %in% snap_at) {
      k <- match(e, snap_at)
      snaps[[k]] <- p
      pp <- pmin(pmax(f$p, 1e-9), 1 - 1e-9)
      loss[k] <- -mean(y * log(pp) + (1 - y) * log(1 - pp))
    }
    # backpropagation: the chain rule, layer by layer
    dz2 <- (f$p - y) / n                       # dL/dz at the output
    dW2 <- as.numeric(t(f$A1) %*% dz2)
    db2 <- sum(dz2)
    dZ1 <- (dz2 %o% p$W2) * (1 - f$A1^2)       # through tanh
    dW1 <- t(dZ1) %*% X
    db1 <- colSums(dZ1)
    p$W1 <- p$W1 - lr * dW1; p$b1 <- p$b1 - lr * db1
    p$W2 <- p$W2 - lr * dW2; p$b2 <- p$b2 - lr * db2
  }
  list(snaps = snaps, loss = loss, epochs = snap_at, d = d)
}
nn_grid <- expand.grid(x1 = seq(-1.5, 1.5, length.out = 40), x2 = seq(-1.5, 1.5, length.out = 40))

# ----------------------------------------------------------------------------
# Lesson 6: overfitting
# ----------------------------------------------------------------------------
truth <- function(x) sin(2 * pi * x)
make_fit_data <- function(seed) {
  set.seed(seed)
  tr <- data.frame(x = (0:14 + runif(15)) / 15);  tr$y <- truth(tr$x) + rnorm(15, 0, 0.25)
  te <- data.frame(x = sort(runif(100, 0.04, 0.96))); te$y <- truth(te$x) + rnorm(100, 0, 0.25)
  list(tr = tr, te = te)
}

# ----------------------------------------------------------------------------
# Lesson 7: a tiny language model (bigram counts)
# ----------------------------------------------------------------------------
corpus <- c(
  "the cat sat on the mat .", "the dog sat on the sofa .", "the cat chased the mouse .",
  "the dog chased the cat .", "the cat slept on the sofa .", "the dog slept on the mat .",
  "the mouse ate the cheese .", "the cat ate the fish .", "the dog ate the bone .",
  "the teacher read the book .", "the student read the book .", "the student passed the exam .",
  "the teacher helped the student .", "the student asked the teacher .",
  "the teacher wrote on the board .", "the student wrote the exam .",
  "the bank approved the loan .", "the bank refused the loan .", "the customer repaid the loan .",
  "the customer asked the bank .", "the bank helped the customer .",
  "the cat sat on the sofa .", "the dog chased the mouse .", "the student sat on the sofa .",
  "the teacher ate the cheese .", "the customer read the book .")
words <- unlist(strsplit(corpus, " "))
bigram <- table(prev = head(words, -1), nxt = tail(words, -1))
vocab <- sort(setdiff(unique(words), "."))
next_probs <- function(prev, temp) {
  cnt <- bigram[prev, ]; cnt <- cnt[cnt > 0]
  p <- cnt / sum(cnt)
  pt <- p^(1 / temp); pt <- pt / sum(pt)
  data.frame(word = names(cnt), count = as.numeric(cnt), p = as.numeric(p), pt = as.numeric(pt))
}

# ----------------------------------------------------------------------------
# Lesson 10: statements to judge
# ----------------------------------------------------------------------------
myths <- list(
  list(s = "\"AI\", \"machine learning\", \"deep learning\" and \"chatbot\" are four names for the same thing.",
       a = "Myth", w = "They are nested. AI is the whole field. Machine learning is the part of AI that learns from data. Deep learning is the part of machine learning that uses neural networks with many layers. A chatbot's language model is one kind of deep learning model (Start · Map of AI)."),
  list(s = "In a machine learning model, programmers write the rules that decide each answer.",
       a = "Myth", w = "Programmers write the form of the function and the training procedure. The behaviour is stored in the parameters, and the parameters are found by minimising a loss on data (Lessons 2 and 3)."),
  list(s = "Training a neural network means adjusting its parameters, step after step, in the direction that reduces a loss.",
       a = "Fact", w = "This is gradient descent. Backpropagation is the method that computes the gradient for every parameter (Lessons 3 and 5)."),
  list(s = "A model that makes zero errors on its training data is the best possible model.",
       a = "Myth", w = "A model can reach zero training error by fitting the noise. The measure that matters is the error on data the model has never seen (Lesson 6)."),
  list(s = "A language model answers by looking up stored sentences in a database.",
       a = "Myth", w = "It computes a probability for every possible next token from its parameters, then picks one token, and repeats. It retrieves documents only when it is connected to a separate search tool, as in RAG (Lessons 7 and 9)."),
  list(s = "A language model can produce a false statement in fluent, confident language.",
       a = "Fact", w = "The model is trained to produce probable text. Probable text and true text coincide often, and not always. The fluency of a sentence carries no information about its truth."),
  list(s = "Setting the temperature to its lowest value makes a language model's answers correct.",
       a = "Myth", w = "A low temperature makes the model choose the most probable token each time, so the output varies less. It changes how the choice is made, not what the model has learned (Lesson 7)."),
  list(s = "An AI agent is a language model placed in a loop: it names an action, a program executes it, and the result is given back to the model.",
       a = "Fact", w = "The model chooses, tools act, the memory records, and the loop repeats until the model answers or a step limit stops it (Lesson 8)."),
  list(s = "With RAG, the language model is retrained on your documents.",
       a = "Myth", w = "The parameters of the model stay unchanged. The relevant passages are found by a search and pasted into the prompt at the moment of the question (Lesson 9)."))

# ----------------------------------------------------------------------------
# Map of AI: a ring network trained once at start-up for the deep learning picture
# ----------------------------------------------------------------------------
map_nn <- train_nn(make_nn_data("ring"), 6, seed = 3)
map_info <- list(
  list(t = "Artificial intelligence", col = "#5b7fa6",
       d = "The whole field: building machines that perform tasks which require intelligence when people do them.",
       w = "<b>Who writes the behaviour?</b> In the first AI systems, people wrote it by hand, as rules and search procedures.",
       y = "<b>Landmark:</b> John McCarthy coined the term \"artificial intelligence\" for the Dartmouth workshop of 1956."),
  list(t = "Machine learning", col = "#3f7fc9",
       d = "The part of AI in which the behaviour is learned from examples. The program adjusts the parameters of a model until its answers match the data.",
       w = "<b>Who writes the behaviour?</b> People supply the examples and choose the form of the model. The machine finds the numbers.",
       y = "<b>Landmark:</b> Arthur Samuel introduced the term \"machine learning\" in 1959, with a program that learned to play draughts."),
  list(t = "Deep learning", col = "#2a6fca",
       d = "The part of machine learning that uses neural networks with many layers. Each layer transforms the output of the layer before it, so the network builds its own intermediate features.",
       w = "<b>Who writes the behaviour?</b> People choose the layers and supply much more data. The machine learns the features and the decision.",
       y = "<b>Landmark:</b> in 2012 a deep network (AlexNet) won the ImageNet image-recognition competition by a wide margin. The current wave of AI started there."),
  list(t = "Generative AI (LLMs)", col = "#1c57a8",
       d = "Deep learning models that produce new content: text, images, sound, code. A large language model (LLM) is the generative model for text: it predicts the next token, again and again.",
       w = "<b>Who writes the behaviour?</b> People supply billions of words of text. The machine learns to continue any text.",
       y = "<b>Landmark:</b> the transformer architecture, the basis of today's LLMs, was published in 2017."))


# Where each circle is met: one recognisable example per circle and per setting.
map_levels <- c("AI without learning: rules and search", "Machine learning", "Deep learning", "Generative AI")
map_sectors <- list(
  "Daily life" = c(
    "Your sat-nav calculating a route: a search through the road network for the fastest path.",
    "Your mailbox moving a message to the spam folder. A streaming service recommending a film from what people with similar tastes watched.",
    "Your phone unlocking when it recognises your face. Dictating a message by voice. Your photo app finding every picture of a beach.",
    "A chat assistant drafting a message for you, summarising a long article or producing an image from a description."),
  "Office work, any job" = c(
    "The calendar tool that finds a meeting slot free for eight people: a search under constraints.",
    "The sales forecast for next quarter. A score ranking the customers most likely to leave.",
    "Automatic transcription of a meeting. Live subtitles translated into another language. Reading the amounts on a scanned invoice.",
    "Summarising a long email thread. Writing the first draft of a report. Producing a spreadsheet formula from a sentence."),
  "Banking and insurance" = c(
    "A rule engine that blocks a card payment above a set limit or holds a transfer to a listed country: rules written by compliance staff.",
    "A credit score: the probability that a borrower defaults, estimated from thousands of past loans. A fraud score on each card payment.",
    "Reading the handwritten amount on a cheque. Checking that the face of a new customer matches the photo on the identity document.",
    "An assistant summarising a 300-page prospectus, or drafting the reply to a customer's complaint for an adviser to review."),
  "Health" = c(
    "The pharmacy software warning that two prescribed medicines interact: a table of rules written by pharmacologists.",
    "A score estimating the risk that a patient returns to hospital within 30 days, computed from the records of past patients.",
    "Detecting signs of disease on X-rays, retina photographs or images of skin lesions.",
    "Drafting the consultation letter from the doctor's notes, for the doctor to check and sign."),
  "Retail and e-commerce" = c(
    "Automatic reordering when stock falls below a threshold. A delivery-round planner searching for the shortest tour.",
    "Forecasting the demand for each product in each shop. \"Customers who bought this also bought\".",
    "Visual search: you photograph a pair of shoes and the site shows similar models. Cameras recognising products at a checkout without barcodes.",
    "Writing thousands of product descriptions. A customer-service assistant answering questions about an order."),
  "Transport and logistics" = c(
    "Building train timetables and crew rosters. Planning the routes of a fleet of delivery vans.",
    "Predicting arrival times and delays. Estimating when a part will fail, so that it is replaced before it does.",
    "Driver-assistance cameras recognising lanes, pedestrians and road signs.",
    "An assistant answering travellers' questions in ordinary language. Drafting an incident report from the driver's notes."),
  "Industry" = c(
    "A fault-diagnosis system following a tree of if-then rules written by engineers.",
    "Predictive maintenance: estimating from vibration and temperature readings when a machine needs servicing.",
    "Cameras on the production line spotting defective parts.",
    "An assistant answering a technician's question from the maintenance manuals. This is RAG (Lesson 9)."),
  "Education" = c(
    "The software building a school timetable under the constraints of rooms, teachers and classes.",
    "Choosing a pupil's next exercise from their past answers. Identifying students at risk of dropping out from attendance and marks.",
    "Reading handwritten answers on scanned exam papers. Automatic subtitles for a recorded lecture.",
    "A tutor assistant explaining a mistake step by step. Producing practice questions on a chapter."),
  "Public services" = c(
    "Calculating a tax or an entitlement to a benefit by applying the legal rules, coded one by one.",
    "Ranking restaurants or tax returns for inspection by estimated risk.",
    "Reading number plates at a toll. Sorting mail by reading handwritten addresses.",
    "An assistant answering citizens' questions about a procedure. Summarising thousands of responses to a public consultation."))

# ----------------------------------------------------------------------------
# Live code: the agent and the RAG system are defined by these two texts.
# The animated diagrams run the same functions, so the diagrams and the code agree.
# ----------------------------------------------------------------------------
AGENT_CODE <- r"---(# ---- 1. THE WORLD: facts the agent can only learn through its tools ----
stock    <- c(kettle = 5, toaster = 0, lamp = 12)
prices   <- c(kettle = 24.90, toaster = 39.00, lamp = 18.50)
delivery <- 4.50

# ---- 2. THE TOOLS: ordinary functions the agent is allowed to call ----
tools <- list(
  check_stock = function(item) if (item %in% names(stock)) stock[[item]] else 0,
  get_price   = function(item) prices[[item]],
  calculator  = function(expression) eval(parse(text = expression))
)

# ---- 3. THE BRAIN: reads the goal and the memory, chooses the next action ----
# In a real agent this function is ONE CALL TO A LANGUAGE MODEL.
# Here a few hand-written rules stand in for the model, so this runs offline.
brain <- function(goal, memory) {
  if (is.null(memory$check_stock))
    return(list(thought = "I do not know the stock. I look it up.",
                tool = "check_stock", input = goal$item))
  if (memory$check_stock < goal$quantity)
    return(list(thought = "The stock is too low. I stop here.", tool = "finish",
                input = paste0("Sorry, only ", memory$check_stock, " ", goal$item,
                               "(s) in stock, and you asked for ", goal$quantity, ".")))
  if (is.null(memory$get_price))
    return(list(thought = "The stock is sufficient. I need the unit price.",
                tool = "get_price", input = goal$item))
  if (is.null(memory$calculator))
    return(list(thought = "I have the price. I compute the total with delivery.",
                tool = "calculator",
                input = paste(goal$quantity, "*", memory$get_price, "+", delivery)))
  list(thought = "I have everything. I answer.", tool = "finish",
       input = paste0("In stock. ", goal$quantity, " ", goal$item, "(s) cost ",
                      sprintf("%.2f", memory$calculator), " euros with delivery."))
}

# ---- 4. THE LOOP: think -> act -> observe, until finished ----
agent <- function(goal, max_steps = 6) {
  memory <- list()
  for (step in seq_len(max_steps)) {
    decision <- brain(goal, memory)
    cat("Step", step, "\n  Thought:     ", decision$thought, "\n")
    if (decision$tool == "finish") {
      cat("  ANSWER:      ", decision$input, "\n")
      return(invisible(decision$input))
    }
    observation <- tools[[decision$tool]](decision$input)
    cat("  Action:      ", decision$tool, "(", decision$input, ")\n")
    cat("  Observation: ", observation, "\n")
    memory[[decision$tool]] <- observation
  }
  cat("Stopped: the step limit was reached before an answer.\n")
}

# ---- 5. RUN IT ----
agent(goal = list(item = "kettle", quantity = 3))
)---"

RAG_CODE <- r"---(# ---- 1. THE DOCUMENTS: private text the model was never trained on ----
documents <- c(
  "Annual leave: every employee receives 25 days of paid holiday per year. Up to 5 unused days carry over to the next year.",
  "Remote work: employees may work from home up to 2 days per week, with the agreement of their manager.",
  "Expenses: travel expenses are refunded within 30 days of sending the receipt. Meals are refunded up to 25 euros per day.",
  "Office hours: the office opens at 8:00 and closes at 19:00, Monday to Friday. It is closed at weekends.",
  "Sick leave: tell your manager before 9:00 on the first day of illness. A medical certificate is required after 3 days.",
  "IT support: reset a password on the helpdesk portal. Laptops are replaced every 4 years.",
  "Training: each employee has a training budget of 1000 euros per year, approved by the manager.",
  "Parking: the car park has 40 spaces and 6 charging points for electric cars."
)

# ---- 2. TEXT -> WORDS: lower case, drop common words, drop a final "s" ----
stop_words <- c("a","an","the","is","are","was","do","does","did","i","my","me","we","our",
  "you","your","to","of","in","on","at","for","from","by","with","and","or","how","what",
  "when","where","who","which","can","may","much","many","get","have","has","it","its",
  "be","up","per","there","this","that","as","after","before","every","each","their")
words_of <- function(text) {
  w <- strsplit(tolower(gsub("[^A-Za-z0-9 ]", " ", text)), " +")[[1]]
  w <- w[!w %in% stop_words]
  w <- sub("s$", "", w)                      # crude: "days" becomes "day"
  w[nchar(w) > 1]
}

# ---- 3. WORDS -> VECTOR: one number per vocabulary word (TF-IDF) ----
doc_words  <- lapply(documents, words_of)
vocabulary <- sort(unique(unlist(doc_words)))
n_docs     <- length(documents)
doc_freq   <- sapply(vocabulary, function(v) sum(sapply(doc_words, function(d) v %in% d)))
idf        <- log((n_docs + 1) / (doc_freq + 1)) + 1     # a rare word weighs more
to_vector  <- function(words) sapply(vocabulary, function(v) sum(words == v)) * idf
doc_vectors <- lapply(doc_words, to_vector)

# ---- 4. RETRIEVE: cosine similarity between the question and each document ----
cosine <- function(a, b) {
  if (sum(a^2) == 0 || sum(b^2) == 0) return(0)
  sum(a * b) / sqrt(sum(a^2) * sum(b^2))
}
retrieve <- function(question, k = 2, min_score = 0.1) {
  q      <- to_vector(words_of(question))
  scores <- sapply(doc_vectors, cosine, b = q)
  best   <- head(order(scores, decreasing = TRUE), k)
  best[scores[best] >= min_score]
}

# ---- 5. AUGMENT: paste the retrieved passages into the prompt ----
build_prompt <- function(question, found) paste0(
  "Answer the question using only the passages below.\n",
  paste0("[", found, "] ", documents[found], collapse = "\n"),
  "\nQuestion: ", question)

# ---- 6. GENERATE: a real system sends the prompt to a language model ----
# Stand-in for the model: it copies the best retrieved passage, with its source.
generate <- function(question, found) {
  if (length(found) == 0)
    return("I cannot answer: no passage in the documents matches the question.")
  paste0(documents[found[1]], " [source: passage ", found[1], "]")
}

# ---- 7. RUN IT ----
question <- "How many days of holiday do I get?"
found    <- retrieve(question, k = 2)
if (length(found) > 0) cat(build_prompt(question, found), "\n\n")
cat("ANSWER: ", generate(question, found), "\n")
)---"

load_code <- function(code) {
  e <- new.env(parent = globalenv())
  utils::capture.output(eval(parse(text = code), e))
  e
}
agent_env <- load_code(AGENT_CODE)
rag_env   <- load_code(RAG_CODE)

# Runs text typed by the user, like the R console: each expression is evaluated and
# visible results are printed. Returns everything printed, plus the error message if any.
run_code <- function(code) {
  out <- character(0); con <- textConnection("out", "w", local = TRUE); sink(con); is_open <- TRUE
  finish <- function() if (is_open) { if (sink.number() > 0) sink(); close(con); is_open <<- FALSE }
  on.exit({ setTimeLimit(elapsed = Inf); finish() })
  env <- new.env(parent = globalenv())
  env$q <- env$quit <- function(...) stop("quit() is switched off in this editor.")
  env$Sys.sleep <- function(...) stop("Sys.sleep() is switched off in this editor.")
  msg <- tryCatch({
    setTimeLimit(elapsed = 5, transient = TRUE)
    withCallingHandlers(
      for (ex in parse(text = code)) {
        r <- withVisible(eval(ex, env)); if (r$visible) print(r$value)
      },
      warning = function(w) { cat("Warning:", conditionMessage(w), "\n"); invokeRestart("muffleWarning") })
    NULL
  }, error = function(e) {
    m <- conditionMessage(e)
    if (grepl("time limit", m)) m <- "The code ran for more than 5 seconds and was stopped. Look for an endless loop."
    paste0(">>> The code stopped with this message:\n", m)
  })
  setTimeLimit(elapsed = Inf); finish()
  res <- paste(c(out, msg), collapse = "\n")
  if (nzchar(res)) res else "(The code ran without error and printed nothing.)"
}

# ----------------------------------------------------------------------------
# The safe setting of the code panels: fixed changes to the code, chosen from a list.
# Each change replaces one whole line of the original code (put = the new line or lines;
# put = character(0) deletes the line). The changed code is built here, on the server,
# from these fixed texts only.
# ----------------------------------------------------------------------------
AGENT_EXERCISES <- list(
  "The original code" = list(edits = list(),
    note = "This is the complete agent. Choose a change in the list: the changed lines are shown in colour and the result updates."),
  "Section 1: the kettle costs 30 instead of 24.90" = list(
    edits = list(list(find = "prices   <- c(kettle = 24.90, toaster = 39.00, lamp = 18.50)", put = "prices   <- c(kettle = 30.00, toaster = 39.00, lamp = 18.50)")),
    note = "You changed a fact of the world, not the agent. The agent reads the new price through its tool. Step 2 shows 30, step 3 computes 3 * 30 + 4.5, and the answer becomes 94.50 euros."),
  "Section 5: the customer wants 9 kettles instead of 3" = list(
    edits = list(list(find = "agent(goal = list(item = \"kettle\", quantity = 3))", put = "agent(goal = list(item = \"kettle\", quantity = 9))")),
    note = "The stock is 5. After one look at the stock the brain chooses to stop. The run has 2 steps instead of 4: the path depends on what the agent observes."),
  "Section 5: the customer wants a toaster" = list(
    edits = list(list(find = "agent(goal = list(item = \"kettle\", quantity = 3))", put = "agent(goal = list(item = \"toaster\", quantity = 3))")),
    note = "The stock of toasters is 0. The agent answers that it cannot serve the order. Not one line of the agent itself has changed: only the goal."),
  "Section 5: a limit of 2 steps" = list(
    edits = list(list(find = "agent(goal = list(item = \"kettle\", quantity = 3))", put = "agent(goal = list(item = \"kettle\", quantity = 3), max_steps = 2)")),
    note = "The agent is stopped before it finishes. The step limit is the safety brake of every agent: it prevents an agent from going round for ever."),
  "Section 2: remove the get_price tool" = list(
    edits = list(list(find = "  get_price   = function(item) prices[[item]],", put = character(0))),
    note = "The brain still asks for get_price, and the tool no longer exists: the code stops with an error at step 2. An agent can only do what its tools allow."),
  "Section 3: change the wording of the answer" = list(
    edits = list(list(find = "       input = paste0(\"In stock. \", goal$quantity, \" \", goal$item, \"(s) cost \",", put = "       input = paste0(\"Good news! \", goal$quantity, \" \", goal$item, \"(s) cost \",")),
    note = "Only the text of the answer changes. In this app the brain is a set of hand-written rules, so its sentences are written in the code. In a real agent a language model writes them."))

RAG_EXERCISES <- list(
  "The original code" = list(edits = list(),
    note = "This is the complete RAG system. Choose a change in the list: the changed lines are shown in colour and the result updates."),
  "Section 7: ask about the training budget" = list(
    edits = list(list(find = "question <- \"How many days of holiday do I get?\"", put = "question <- \"What is the training budget?\"")),
    note = "A different question retrieves a different passage. Passage 7 wins, and the answer is copied from it."),
  "Sections 1 and 7: add a passage about the canteen, then ask about lunch" = list(
    edits = list(list(find = "  \"Parking: the car park has 40 spaces and 6 charging points for electric cars.\"",
                      put = c("  \"Parking: the car park has 40 spaces and 6 charging points for electric cars.\",", "  \"Canteen: lunch is served from 12:00 to 14:00.\"")),
                 list(find = "question <- \"How many days of holiday do I get?\"", put = "question <- \"When is lunch served?\"")),
    note = "The system answers from a passage added a moment ago, with no training. This is the main advantage of RAG: to update the answers, you update the documents."),
  "Section 7: keep 1 passage instead of 2" = list(
    edits = list(list(find = "found    <- retrieve(question, k = 2)", put = "found    <- retrieve(question, k = 1)")),
    note = "Read the prompt: it now contains one passage. A small k gives the model less to read. A large k adds passages that are less relevant."),
  "Section 1: 30 days of holiday instead of 25" = list(
    edits = list(list(find = "  \"Annual leave: every employee receives 25 days of paid holiday per year. Up to 5 unused days carry over to the next year.\",",
                      put = "  \"Annual leave: every employee receives 30 days of paid holiday per year. Up to 5 unused days carry over to the next year.\",")),
    note = "The answer follows the document. Nothing about the model has changed: only the text it is given to read."),
  "Section 7: ask with the word vacation" = list(
    edits = list(list(find = "question <- \"How many days of holiday do I get?\"", put = "question <- \"How much vacation do I have?\"")),
    note = "The search fails: this retriever compares words, and the word vacation is not the word holiday. Real systems use vectors that encode meaning, which solves this case."))

# Applies the edits of one exercise. Returns every line to show (kind: same, old, new) and the code to run.
apply_edits <- function(code, edits) {
  lines <- character(0); kind <- character(0)
  for (l in strsplit(code, "\n")[[1]]) {
    e <- Filter(function(e) identical(e$find, l), edits)
    if (length(e)) { lines <- c(lines, l, e[[1]]$put); kind <- c(kind, "old", rep("new", length(e[[1]]$put))) }
    else { lines <- c(lines, l); kind <- c(kind, "same") }
  }
  list(lines = lines, kind = kind, code = paste(lines[kind != "old"], collapse = "\n"))
}
# Every line to replace must exist exactly once in the original code: checked when the app starts.
local(for (set in list(list(AGENT_CODE, AGENT_EXERCISES), list(RAG_CODE, RAG_EXERCISES))) {
  ln <- strsplit(set[[1]], "\n")[[1]]
  for (ex in set[[2]]) for (e in ex$edits) stopifnot(sum(ln == e$find) == 1)
})
# The code with its changed lines in colour: a removed line in red and struck through, a new line in green.
code_view <- function(res, id) {
  mark <- c(same = "  ", old = "- ", new = "+ ")
  css <- c(same = "", old = "background:#fde3e3;color:#8a1f1f;text-decoration:line-through;", new = "background:#dff5e4;color:#14532d;font-weight:700;")
  first <- which(res$kind != "same")[1]
  # one string with no line break between the lines: inside <pre> a line break would show as an empty line
  rows <- paste0(vapply(seq_along(res$lines), function(i) sprintf("<span%s style=\"display:block;white-space:pre;padding:0 6px;%s\">%s</span>",
    if (!is.na(first) && i == first) " class=\"first-change\"" else "", css[[res$kind[i]]],
    htmltools::htmlEscape(paste0(mark[[res$kind[i]]], res$lines[i]))), ""), collapse = "")
  tagList(
    tags$pre(id = id, class = "code-view", HTML(rows)),
    tags$script(HTML(sprintf("(function(){var p=document.getElementById('%s');if(!p)return;var f=p.querySelector('.first-change');p.scrollTop=f?Math.max(f.offsetTop-p.offsetTop-90,0):0;})();", id))))
}
# The two columns of a code panel, in either setting.
code_panel <- function(prefix, title_free, title_fixed, intro_free, intro_fixed, code, exercises, try_free) {
  n <- length(strsplit(code, "\n")[[1]])
  if (FREE_CODE_EDITORS) fluidRow(
    column(7, h4(title_free), p(sprintf(intro_free, n)),
           tags$textarea(id = paste0(prefix, "_code"), class = "form-control code", rows = 34, spellcheck = "false", code),
           actionButton(paste0(prefix, "_reset"), "Restore the original code", class = "btn-secondary btn-sm")),
    column(5, h4("Result"), verbatimTextOutput(paste0(prefix, "_out")), try_free))
  else fluidRow(
    column(7, h4(title_fixed), p(sprintf(intro_fixed, n)),
           selectInput(paste0(prefix, "_ex"), "Choose a change to make to the code", names(exercises), width = "100%"),
           uiOutput(paste0(prefix, "_view"))),
    column(5, h4("Result"), verbatimTextOutput(paste0(prefix, "_out")), uiOutput(paste0(prefix, "_note")),
           p(style = "font-size:.9em;color:#5b6573", "In this online version the changes come from a list. The same app, run on your own computer, lets you type any code.")))
}

# The agent's run, recorded event by event for the animated diagram.
agent_trace <- function(item, quantity, max_steps = 6) {
  e <- agent_env; goal <- list(item = item, quantity = quantity); memory <- list()
  ev <- list(list(kind = "goal", text = sprintf("A customer asks: are %d %s(s) in stock, and what do they cost with delivery?", quantity, item)))
  add <- function(...) ev[[length(ev) + 1]] <<- list(...)
  for (step in seq_len(max_steps)) {
    d <- e$brain(goal, memory)
    add(kind = "think", step = step, text = d$thought)
    if (d$tool == "finish") { add(kind = "answer", text = d$input); break }
    obs <- e$tools[[d$tool]](d$input)
    add(kind = "act", tool = d$tool, text = sprintf("%s(\"%s\")", d$tool, d$input))
    add(kind = "observe", tool = d$tool, text = format(obs))
    memory[[d$tool]] <- obs
  }
  ev
}

# Half the width and half the height of a box of the flow diagrams, in pixels, estimated from its text.
label_half_px <- function(lab, size) {
  fs <- size * 2.845; ln <- strsplit(lab, "\n")[[1]]
  wd <- max(sapply(ln, function(x) { ch <- strsplit(x, "")[[1]]; sum(ifelse(ch == " ", 0.3, ifelse(grepl("[A-Z0-9>]", ch), 0.7, 0.56))) })) * fs
  c(wd / 2 + 0.6 * fs + 2, length(ln) * fs / 2 + 0.6 * fs + 2)
}

# A small helper that draws a flow diagram: boxes, arrows, one active box.
# px = width and height of the plot in pixels: when it is given, each arrow starts and ends
# at the edge of its two boxes, whatever the width of the screen. A node with draw = FALSE
# is used to place arrows only; its box is drawn by the caller.
flow_plot <- function(nodes, edges, xlim, ylim, size = 4.3, px = NULL) {
  if (is.null(nodes$draw)) nodes$draw <- TRUE
  ed <- merge(merge(edges, nodes[, c("id", "x", "y")], by.x = "from", by.y = "id"),
              nodes[, c("id", "x", "y")], by.x = "to", by.y = "id", suffixes = c("", "e"))
  t0 <- rep(0.3, nrow(ed)); t1 <- rep(0.7, nrow(ed))
  if (length(px) == 2 && all(is.finite(px)) && all(px > 50)) {
    hs <- t(sapply(nodes$label, label_half_px, size = size)); rownames(hs) <- nodes$id
    ux <- px[1] / (diff(xlim) * 1.1); uy <- px[2] / (diff(ylim) * 1.1)          # pixels per unit (the axes add 5% on each side)
    for (i in seq_len(nrow(ed))) {
      dx <- abs(ed$xe[i] - ed$x[i]) * ux; dy <- abs(ed$ye[i] - ed$y[i]) * uy; len <- sqrt(dx^2 + dy^2)
      out <- function(h) min(if (dx > 0) h[1] / dx else Inf, if (dy > 0) h[2] / dy else Inf)   # where the line leaves a box
      a <- out(hs[as.character(ed$from[i]), ]) + 5 / len; b <- 1 - out(hs[as.character(ed$to[i]), ]) - 7 / len
      if (is.finite(a) && is.finite(b) && b - a > 0.08) { t0[i] <- a; t1[i] <- b }
    }
  }
  ed$x0 <- ed$x + t0 * (ed$xe - ed$x); ed$y0 <- ed$y + t0 * (ed$ye - ed$y)
  ed$x1 <- ed$x + t1 * (ed$xe - ed$x); ed$y1 <- ed$y + t1 * (ed$ye - ed$y)
  flat <- abs(ed$ye - ed$y) < 0.1                      # label above a flat arrow, beside a sloping one
  ed$ly <- ifelse(flat, 0.14, 0); ed$lx <- ifelse(flat, 0, ifelse(ed$ye > ed$y, -0.36, 0.45))
  g <- ggplot()
  for (a in c(FALSE, TRUE)) if (any(ed$active == a))
    g <- g + geom_segment(data = ed[ed$active == a, ], aes(x0, y0, xend = x1, yend = y1),
                          colour = if (a) ORANGE else "#9aa5b8", linewidth = if (a) 1.8 else 0.8,
                          arrow = arrow(length = unit(0.13, "inches"), type = "closed"))
  if (!is.null(ed$lab)) for (a in c(FALSE, TRUE)) if (any(ed$active == a))
    g <- g + geom_text(data = ed[ed$active == a, ], aes((x0 + x1) / 2 + lx, (y0 + y1) / 2 + ly, label = lab),
                       colour = if (a) ORANGE else "#6b7280", size = 3.6, fontface = "italic")
  g + geom_label(data = nodes[nodes$draw, ], aes(x, y, label = label, fill = active, colour = active), size = size,
                 fontface = "bold", label.padding = unit(0.6, "lines"), label.r = unit(0.45, "lines"),
                 lineheight = 0.95, show.legend = FALSE) +
    scale_fill_manual(values = c(`FALSE` = "#eef2f7", `TRUE` = BLUE)) +
    scale_colour_manual(values = c(`FALSE` = "#33415c", `TRUE` = "white")) +
    coord_cartesian(xlim = xlim, ylim = ylim) + theme_void()
}

# ----------------------------------------------------------------------------
# Guided tour of the opening section (added on top of the page; it changes nothing
# in the page itself). An orange frame, a number and a moving arrow show which part
# to look at; a small panel at the bottom says what to do and moves to the next part.
# ----------------------------------------------------------------------------
TOUR_CSS <- r"---(
#tour_bar{margin:0 0 14px 0}
#tour_start{font-weight:600;animation:tourGlow 1.6s ease-in-out infinite}
@keyframes tourGlow{0%,100%{box-shadow:0 0 0 0 rgba(232,116,59,.55)}50%{box-shadow:0 0 0 10px rgba(232,116,59,0)}}
#tour_box{position:absolute;display:none;z-index:1000;pointer-events:none;border:3px solid #e8743b;border-radius:14px;
  transition:top .35s ease,left .35s ease,width .35s ease,height .35s ease;animation:tourPulse 1.4s ease-in-out infinite}
@keyframes tourPulse{0%,100%{box-shadow:0 0 0 0 rgba(232,116,59,.45)}50%{box-shadow:0 0 0 9px rgba(232,116,59,0)}}
#tour_badge{position:absolute;top:-19px;left:-15px;width:36px;height:36px;border-radius:50%;background:#e8743b;color:#fff;
  font-weight:700;font-size:19px;line-height:36px;text-align:center;box-shadow:0 2px 6px rgba(0,0,0,.25)}
#tour_arrow{display:none}
@keyframes tourBounce{0%,100%{transform:translateY(-9px)}50%{transform:translateY(5px)}}
#tour_panel{position:absolute;display:none;z-index:1050;white-space:nowrap;font-size:.86em;line-height:1.35;
  background:#fff;border-radius:10px;border-top:4px solid #e8743b;box-shadow:0 4px 18px rgba(0,0,0,.26);padding:6px 10px;
  transition:top .35s ease,left .35s ease}
#tour_panel .tour-title,#tour_panel .tour-text{display:none}
#tour_panel .tour-count{font-size:.78em;font-weight:700;color:#e8743b;text-transform:uppercase;letter-spacing:.04em}
#tour_panel .tour-title{font-size:1.08em;font-weight:700;color:#2c3e50;margin:0 0 2px 0}
#tour_panel .tour-text{margin:0 0 6px 0;color:#1f2937}
#tour_panel .btn{padding:2px 9px;font-size:.92em}
#tour_panel .tour-bar{display:inline-block;vertical-align:middle;width:80px;height:7px;border-radius:4px;background:#d5dbe5;overflow:hidden}
#tour_panel .tour-fill{height:100%;background:#e8743b;transition:width .3s ease}
#tour_panel .tour-pos{display:none}
#tour_panel .tour-buttons{margin-left:14px}
)---"

TOUR_JS <- r"---(
$(function () {
  var names = ['Artificial intelligence', 'Machine learning', 'Deep learning', 'Generative AI (LLMs)'];
  var inText = ['artificial intelligence', 'machine learning', 'deep learning', 'generative AI'];
  var circleText = [
    'The first and largest circle is artificial intelligence: the whole field. Everything else on this page is inside it.',
    'A second circle appears inside the first. Machine learning is a part of artificial intelligence.',
    'A third circle appears, inside machine learning. Deep learning is a part of machine learning.',
    'The smallest circle appears, inside deep learning. Generative AI, which includes large language models, is a part of deep learning.'];
  var demoText = [
    'You are the programmer. Move the two sliders to write a spam rule by hand, and watch the percentage of emails classified correctly.',
    'The same emails. This time the machine found the dividing line from 90 labelled examples. Nobody set a threshold.',
    'A neural network separates healthy machines from faulty ones with a curved boundary that no short rule describes.',
    'Press "Write three new sentences" several times. The model produces new text each time. This is the end of the tour: Lesson 1 comes next.'];
  var intro  = function () { var c = $('#map_pick').parent(); return [c.children('h4').first(), c.children('div').first()]; };
  var rings  = function () { return [$('#map_pick'), $('#map_rings')]; };
  var defn   = function () { return [$('#map_text')]; };
  var meet   = function () { return [$('#map_sector').closest('.shiny-input-container'), $('#map_examples')]; };
  var demo   = function () { return [$('#map_demo')]; };
  // Step 1 is the introduction, shown with all four circles. Steps 2 to 5 are then repeated for each circle.
  var steps = [{ pick: 4, badge: 1, head: 'Step 1 of 5', title: 'Read this first', parts: intro,
                 text: 'Four words are used as if they meant the same thing. They are four circles, each one inside the one before it. The picture below shows all four.' }];
  names.forEach(function (n, k) {
    var head = function (b) { return 'Circle ' + (k + 1) + ' of 4 · step ' + b + ' of 5'; };
    steps.push({ pick: k + 1, badge: 2, head: head(2), title: 'Look at the circle: ' + n, parts: rings, text: circleText[k] });
    steps.push({ pick: k + 1, badge: 3, head: head(3), title: 'Read the definition', parts: defn,
                 text: 'This card describes ' + inText[k] + ': what it is, who writes the behaviour of such a system, and a landmark date.' });
    steps.push({ pick: k + 1, badge: 4, head: head(4), title: 'Choose a setting you know', parts: meet,
                 text: 'Pick daily life or your own sector. The yellow row is this circle in that setting. Compare it with the other three rows.' });
    steps.push({ pick: k + 1, badge: 5, head: head(5), title: 'Try the demonstration', parts: demo, text: demoText[k] });
  });
  var arrow = '<svg id="tour_arrow" width="44" height="54" viewBox="0 0 44 54"><path d="M22 4 L22 40" stroke="#e8743b" stroke-width="7" stroke-linecap="round"/>' +
              '<path d="M7 27 L22 49 L37 27" fill="none" stroke="#e8743b" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  $('body').append('<div id="tour_box"><div id="tour_badge"></div>' + arrow + '</div>' +
    '<div id="tour_panel"><div class="tour-count"></div><div class="tour-title"></div><p class="tour-text"></p>' +
    '<div class="tour-bar"><div class="tour-fill"></div></div><span class="tour-pos"></span><span class="tour-buttons">' +
    '<button type="button" id="tour_back" class="btn btn-sm btn-outline-secondary">Back</button> ' +
    '<button type="button" id="tour_next" class="btn btn-sm btn-warning">Next</button> ' +
    '<button type="button" id="tour_close" class="btn btn-sm btn-outline-secondary">Close</button></span></div>');
  var at = -1, timer = null;

  // The rectangle of one part of the page. Some versions of Shiny give an output area no
  // rectangle of its own (its content is laid out as if the area were absent); the
  // rectangle is then measured from the content inside it.
  function box(node) {
    var b = node.getBoundingClientRect();
    if (b.width > 0 && b.height > 0) return b;
    var rg = document.createRange(); rg.selectNodeContents(node); b = rg.getBoundingClientRect();
    if (b.width > 0 && b.height > 0) return b;
    var u = null;
    Array.prototype.forEach.call(node.children, function (ch) {
      var c = box(ch); if (!c) return;
      u = u ? { top: Math.min(u.top, c.top), left: Math.min(u.left, c.left), right: Math.max(u.right, c.right), bottom: Math.max(u.bottom, c.bottom) }
            : { top: c.top, left: c.left, right: c.right, bottom: c.bottom };
    });
    if (!u) return null;
    u.width = u.right - u.left; u.height = u.bottom - u.top; return u;
  }
  function area() {                       // the rectangle that surrounds all parts of the current step
    var r = null;
    steps[at].parts().forEach(function (el) {
      if (!el || !el.length) return;
      var b = box(el[0]);
      if (!b) return;
      var t = b.top + window.scrollY, l = b.left + window.scrollX;
      r = r ? { top: Math.min(r.top, t), left: Math.min(r.left, l), right: Math.max(r.right, l + b.width), bottom: Math.max(r.bottom, t + b.height) }
            : { top: t, left: l, right: l + b.width, bottom: t + b.height };
    });
    return r;
  }
  function place() {
    if (at < 0) return;
    var r = area(); if (!r) return;
    var pad = 7, left = Math.max(r.left - pad, 3), width = Math.min(r.right + pad, document.documentElement.clientWidth - 3) - left;
    $('#tour_box').css({ display: 'block', top: r.top - pad, left: left, width: width, height: r.bottom - r.top + 2 * pad });
    // the control box sits just above the frame, beside the number, where the arrow used to be
    var p = $('#tour_panel'), pw = p.outerWidth(), ph = p.outerHeight();
    p.css({ top: Math.max(r.top - pad - ph - 6, 2), left: Math.max(Math.min(left + 30, document.documentElement.clientWidth - pw - 4), 4) });
  }
  function show(i) {
    at = i; var s = steps[i];
    var radio = $('#map_pick input[value="' + s.pick + '"]');           // the tour selects the circle itself
    if (!radio.prop('checked')) radio.prop('checked', true).trigger('change');
    $('#tour_badge').text(s.badge);
    $('#tour_panel .tour-count').text(s.head);
    $('#tour_panel .tour-title').text(s.title);
    $('#tour_panel .tour-text').text(s.text);
    $('#tour_panel .tour-fill').css('width', (100 * (i + 1) / steps.length) + '%');
    $('#tour_panel .tour-pos').text((i + 1) + ' / ' + steps.length);
    $('#tour_back').prop('disabled', i === 0);
    $('#tour_next').text(i === steps.length - 1 ? 'Finish' : 'Next');
    $('#tour_panel').show();
    place();
    var r = area(); if (r) window.scrollTo({ top: Math.max(r.top - 190, 0), behavior: 'smooth' });
    if (!timer) timer = setInterval(place, 250);    // follow the page when a chart changes size
  }
  function stop() {
    at = -1; clearInterval(timer); timer = null;
    $('#tour_box, #tour_panel').hide();
  }
  $(document).on('click', '#tour_start', function () { show(0); });
  $(document).on('click', '#tour_next', function () { if (at === steps.length - 1) stop(); else show(at + 1); });
  $(document).on('click', '#tour_back', function () { if (at > 0) show(at - 1); });
  $(document).on('click', '#tour_close', stop);
  // The tour follows the reader: a circle selected by hand moves the tour to that circle,
  // at the same kind of step (from the introduction, to the first step of that circle).
  $(document).on('change', '#map_pick input', function () {
    if (at < 0) return;
    var c = parseInt($('#map_pick input:checked').val(), 10);
    if (!c || steps[at].pick === c) return;
    show(1 + (c - 1) * 4 + (at === 0 ? 0 : steps[at].badge - 2));
  });
  $(document).on('shown.bs.tab', function () { if (at >= 0) stop(); });   // leaving the section ends the tour
  $(window).on('resize', place);
});
)---"

# ----------------------------------------------------------------------------
# Lesson 1: the loop of the step cards repeated 40 times on the same flat
# (x = 80 m², y = 390, start w = 3, b = 50, learning rate 0.00001; only w is updated)
# ----------------------------------------------------------------------------
one_flat <- local({
  w <- 3; b <- 50; x <- 80; y <- 390; eta <- 0.00001; rows <- list()
  for (turn in 0:40) {
    pred <- w * x + b
    rows[[turn + 1]] <- data.frame(turn = turn, w = w, pred = pred, err = pred - y)
    w <- w - eta * 2 * (pred - y) * x
  }
  do.call(rbind, rows)
})

# =============================================================================
# UI
# =============================================================================
card <- function(...) div(style = "background:#f6f8fb;border-radius:10px;padding:14px 16px;margin-bottom:14px;overflow-x:auto;", ...)
try_this <- function(...) div(style = "background:#fff8e6;border-left:4px solid #f0b429;border-radius:6px;padding:10px 14px;margin-bottom:14px;",
                              tags$b("Try this"), tags$ol(style = "margin-bottom:0;padding-left:20px;", ...))

# Summary box shown at the end of Lessons 1 to 3
lesson_summary <- function(...) {
  div(style = "margin:6px 0 18px 0;padding:10px 16px;border-left:5px solid #2c3e50;background:#f4f6f8;border-radius:4px",
      tags$span(style = "font-size:.78em;font-weight:700;letter-spacing:.05em;color:#2c3e50", "SUMMARY OF THIS LESSON"), ...)
}

# "Please wait" indicator: a moving bar and a short message at the top of the page.
# It appears when the page takes more than 0.4 s to update, and while the app loads.
# It stays hidden during a Play animation, where the charts change by design.
BUSY_CSS <- r"---(
#busy_wrap{position:fixed;top:0;left:0;right:0;z-index:3000;pointer-events:none;display:none}
#busy_wrap.on{display:block}
#busy_bar{height:5px;background:#d9f3ec;overflow:hidden}
#busy_bar:before{content:"";display:block;height:100%;width:35%;background:#18bc9c;animation:busy_slide 1.1s linear infinite}
@keyframes busy_slide{0%{margin-left:-35%}100%{margin-left:100%}}
#busy_msg{display:table;margin:8px auto 0 auto;padding:6px 16px;border-radius:18px;background:#2c3e50;color:#fff;font-size:.92em;font-weight:600;box-shadow:0 2px 8px rgba(0,0,0,.3)}
)---"
BUSY_JS <- r"---(
(function(){
  var showTimer = null, shownAt = 0, firstIdle = false, quietUntil = 0, lost = false;
  // a click on Play or Pause, or the choice of a circle on the map, starts or stops an animation: no message then
  $(document).on('shiny:inputchanged', function(e){ if (/_play$/.test(e.name) || e.name === 'map_pick') quietUntil = Date.now() + 2500; });
  function wrap(){ return document.getElementById('busy_wrap'); }
  function playing(){ return Array.prototype.some.call(document.querySelectorAll('.tab-pane.active .btn'), function(b){ return b.textContent.indexOf('Pause') >= 0; }); }
  function message(){
    if (!firstIdle) return 'Loading the app… please wait';
    var a = document.querySelector('ul.navbar-nav a.nav-link.active'), t = a ? a.textContent : '';
    if (t.indexOf('5 ·') === 0) return 'Training the network and drawing the charts… please wait';
    if (t.indexOf('6 ·') === 0) return 'Fitting the 12 models and drawing the charts… please wait';
    return 'Updating the page… please wait';
  }
  function show(){ var w = wrap(); if (!w || lost || playing() || Date.now() < quietUntil) return; document.getElementById('busy_msg').textContent = message(); w.classList.add('on'); shownAt = Date.now(); }
  function hide(){ clearTimeout(showTimer); showTimer = null; var w = wrap(); if (!w) return;
    var left = 350 - (Date.now() - shownAt);            // stay visible at least 0.35 s, so it never flashes
    setTimeout(function(){ if (!showTimer) w.classList.remove('on'); }, Math.max(0, left)); }
  $(document).on('shiny:busy', function(){ if (!firstIdle) return; clearTimeout(showTimer); showTimer = setTimeout(show, 400); });
  $(document).on('shiny:idle', function(){ firstIdle = true; hide(); });
  // R has stopped or the connection is lost: nothing more will arrive, so the bar is removed for good
  $(document).on('shiny:disconnected', function(){ lost = true; clearTimeout(showTimer); showTimer = null; var w = wrap(); if (w) w.classList.remove('on'); });
})();
)---"

ui <- navbarPage(
  title = "How AI Really Works", collapsible = TRUE,
  theme = bslib::bs_theme(version = 5, bootswatch = "flatly"),
  header = tagList(withMathJax(),
                   tags$style(HTML(TOUR_CSS)), tags$script(HTML(TOUR_JS)),      # guided tour of the opening section
                   tags$style(HTML(BUSY_CSS)), tags$script(HTML(BUSY_JS)),      # "please wait" indicator
                   div(id = "busy_wrap", class = "on", div(id = "busy_bar"), div(id = "busy_msg", "Loading the app… please wait")),
                   # on a phone, close the menu once a lesson has been chosen
                   tags$script(HTML("$(document).on('click', '.navbar-collapse .nav-link', function() { var m = document.querySelector('.navbar-collapse.show'); if (m && window.bootstrap) bootstrap.Collapse.getOrCreateInstance(m).hide(); });")),
                   tags$style(HTML(".btn > *{pointer-events:none} .MathJax_Display{overflow-x:auto;overflow-y:hidden;max-width:100%} .irs-grid-text{font-size:10px} h4{margin-top:6px} .shiny-plot-output{margin-bottom:10px} pre.code-view{font-family:Consolas,Menlo,monospace;font-size:12.5px;line-height:1.45;max-height:640px;overflow:auto;background:#fbfcfe;border:1px solid #d5dbe1;border-radius:8px;padding:8px 0;margin-bottom:10px} textarea.code{font-family:Consolas,Menlo,monospace;font-size:12.5px;line-height:1.35;white-space:pre;overflow-x:auto;background:#fbfcfe} pre.shiny-text-output{font-size:12.5px;white-space:pre-wrap;background:#1f2a3a;color:#e8eef7;border-radius:8px;padding:12px}"))),

  # ------------------------------------------------------------ Map of AI
  tabPanel("Start · Map of AI",
    div(id = "tour_bar",
        tags$button(id = "tour_start", type = "button", class = "btn btn-warning", "Guide me through the four circles"),
        span(style = "margin-left:10px;color:#5b6573", "New here? An orange frame shows you where to look, in order.")),
    fluidRow(
      column(5,
        h4("Four words, four nested circles"),
        card(p("\"AI\", \"machine learning\", \"deep learning\" and \"generative AI\" are used as if they meant the same thing. They do not: each one is a part of the one before it."),
             p(tags$b("In academic terms:"), " machine learning is a subfield of artificial intelligence, deep learning is a subfield of machine learning, and today's generative AI is built on deep learning."),
             p(style = "margin-bottom:0", tags$b("The four are linked."), " Each one grew out of the one before it and uses its ideas. A large language model is, at the same time, generative AI, deep learning, machine learning and artificial intelligence.")),
        radioButtons("map_pick", NULL, inline = FALSE, selected = 1,
                     c("Artificial intelligence" = 1, "Machine learning" = 2, "Deep learning" = 3, "Generative AI (LLMs)" = 4)),
        plotOutput("map_rings", height = 420)),
      column(7,
        uiOutput("map_text"),
        selectInput("map_sector", "Where do I meet it? Choose a setting you know:", names(map_sectors), width = "100%"),
        uiOutput("map_examples"),
        uiOutput("map_demo"))
    )),

  # --------------------------------------------------------------- Lesson 1
  tabPanel("1 · The one idea",
    div(style = "margin:0 0 14px 0;padding:8px 14px;border-left:5px solid #18bc9c;background:#eefaf7;border-radius:4px",
        tags$span(style = "font-size:.78em;font-weight:700;letter-spacing:.05em;color:#128f76", "WHERE YOU ARE"), br(), "The overview: one turn of the whole loop, with a single flat. Lessons 2 and 3 then take the loop apart."),
    fluidRow(
      column(5,
        h4("What is AI?"),
        div(style = "margin:0 0 10px 0;padding:7px 12px;border-left:5px solid #2c3e50;background:#ffffff;border-radius:4px;box-shadow:0 1px 3px rgba(0,0,0,.08)",
            tags$span(style = "font-size:.78em;font-weight:700;letter-spacing:.05em;color:#2c3e50", "THE GENERAL RECIPE"), br(), "This column holds for every model that learns from data, from the smallest to the largest."),
        card(p("Almost every AI system in use today is built from the same four ingredients:"),
             tags$ul(tags$li(tags$b("A model:"), " a mathematical function with adjustable numbers called ", tags$b("parameters"), "."),
                     tags$li(tags$b("Data:"), " examples of inputs with the correct outputs."),
                     tags$li(tags$b("A loss:"), " one number that measures how wrong the model is on the data."),
                     tags$li(tags$b("An optimiser:"), " a procedure that changes the parameters to make the loss smaller.")),
             p("\"Learning\" means repeating the four stages of the loop on the right, thousands or billions of times. Lessons 2 to 7 open each box. Lessons 8 and 9 show two systems built around a language model: agents and RAG.")),
        div(style = "background:#f6f8fb;border-left:5px solid #2c3e50;border-radius:10px;padding:14px 16px;margin-bottom:14px;",
            tags$b("What each ingredient does"),
            tags$ul(style = "margin-top:6px",
                    tags$li(tags$b("The data is what the model is fed."), " It is the only ingredient that comes from outside."),
                    tags$li(tags$b("The parameters are what gets learned."), " They start at arbitrary values and change at every turn of the loop. They are the result of the learning, not an input to it."),
                    tags$li(tags$b("The loss and the optimiser are how the learning happens."), " The loss measures how wrong the current parameters are on the data. The optimiser uses that measurement to change the parameters a little, in the direction that reduces the error.")),
            tags$b("One turn of the loop"),
            tags$ol(style = "margin-top:6px",
                    tags$li("Feed the model an example (data)."),
                    tags$li("The model predicts with its current parameters."),
                    tags$li("Compare the prediction with the correct answer (loss)."),
                    tags$li("Adjust the parameters slightly (optimiser).")),
            p(style = "margin-bottom:0", "At the end, the data has not changed and the method has not changed. Only the parameters have. Everything the model knows is stored in them.")),
        card(p("$$\\hat{y} = f(x;\\,\\theta) \\qquad\\qquad \\theta^{*} = \\arg\\min_{\\theta}\\; L(\\theta)$$"),
             p("\\(x\\) is the input, \\(\\hat{y}\\) the prediction, \\(\\theta\\) the parameters, \\(L\\) the loss. Training searches for the parameters \\(\\theta^{*}\\) with the smallest loss.")),
        card(p(style = "margin-bottom:0", "The tab ", tags$b("Start · Map of AI"), " places this idea on the map: it is the definition of machine learning, the second circle."))),
      column(7,
        h4("The learning loop, one turn at a time"),
        div(style = "margin:0 0 10px 0;padding:7px 12px;border-left:5px solid #e8743b;background:#ffffff;border-radius:4px;box-shadow:0 1px 3px rgba(0,0,0,.08)",
            tags$span(style = "font-size:.78em;font-weight:700;letter-spacing:.05em;color:#e8743b", "ONE EXAMPLE OF THE RECIPE"), br(), "Predicting the price of a flat with a straight line. This model is called a ", tags$b("linear regression"), ": the simplest model that learns."),
        fluidRow(column(3, br(), actionButton("loop_play", "▶ Play", class = "btn-success", width = "100%")),
                 column(9, sliderInput("loop_step", "Stage of the loop (move by hand when paused)", 1, 4, 1, step = 1, width = "100%"))),
        plotOutput("loop_plot", height = 380),
        uiOutput("loop_text"),
        div(style = "background:#f6f8fb;border-left:5px solid #e8743b;border-radius:10px;padding:14px 16px;margin-bottom:14px;",
            tags$b("One turn is not enough to train a model"),
            p(style = "margin-top:6px", "After one turn the prediction has moved from 290 to 302.8. The real price is 390: the model is still far from it. This is expected. Here is the same flat when the four stages are repeated, turn after turn:"),
            tags$table(class = "table table-sm", style = "max-width:440px;background:white;margin-bottom:10px",
              tags$thead(tags$tr(tags$th("Turn"), tags$th("w"), tags$th("Prediction"), tags$th("Error"))),
              tags$tbody(lapply(c(0, 1, 2, 5, 10, 20, 40), function(k) {
                r <- one_flat[one_flat$turn == k, ]
                tags$tr(tags$td(if (k == 0) "start" else k), tags$td(sprintf("%.2f", r$w)), tags$td(sprintf("%.1f", r$pred)),
                        tags$td(sub("-", "−", sprintf("%.1f", r$err))))
              }))),
            p(sprintf("Each turn removes a small part of the error: %.0f%% of it in this example. Training means repeating the four stages until the error is small. Here, after 40 turns, the prediction is within %.1f thousand € of the real price.",
                      100 * (1 - one_flat$err[2] / one_flat$err[1]), abs(one_flat$err[41]))),
            p(style = "margin-bottom:0", "Real training repeats the loop on many flats at once, not on one. Lesson 3 does it with 30 flats.")),
        div(style = "background:#f6f8fb;border-left:5px solid #e8743b;border-radius:10px;padding:14px 16px;margin-bottom:14px;",
            tags$b("What each ingredient does in this example"),
            tags$ul(style = "margin-top:6px",
                    tags$li(tags$b("Fed to the model:"), " the flats with their real prices. Here, one flat of 80 m² sold for 390 thousand €."),
                    tags$li(tags$b("Learned:"), " the two numbers w and b. They start at 3 and 50 and change at every turn of the loop."),
                    tags$li(tags$b("How the learning happens:"), " the squared error measures how wrong w and b are on the flat. Gradient descent uses it to change w a little, from 3 to 3.16.")),
            tags$b("One turn of the loop, with the numbers"),
            tags$ol(style = "margin-top:6px",
                    tags$li("Feed the model the flat: 80 m², real price 390."),
                    tags$li("The model predicts with its current w and b: 3 × 80 + 50 = 290."),
                    tags$li("Compare 290 with 390: the error is −100 and the loss is 10,000."),
                    tags$li("Adjust w slightly: 3 becomes 3.16, and the prediction becomes 302.8.")),
            p(style = "margin-bottom:0", "The flat has not changed and the method has not changed. Only w has (b is adjusted in the same way). Everything this model knows about flat prices is stored in the two numbers w and b.")))
    ),
    lesson_summary(
      p(style = "margin:4px 0 6px 0", tags$b("What learning is."), " A machine learns by repeating one loop of four stages: take the data, predict, measure the error (the loss), update the parameters."),
      tags$ul(style = "margin-bottom:6px",
              tags$li("The left column gives the general recipe. It holds for every model."),
              tags$li("The right column applies the recipe to one example: linear regression, on one flat."),
              tags$li("One turn is not enough. The loop is repeated until the error is small.")),
      p(style = "margin-bottom:0", tags$b("In one line:"), " Lesson 1 is the loop."))),

  # --------------------------------------------------------------- Lesson 2
  tabPanel("2 · A model",
    div(style = "margin:0 0 14px 0;padding:8px 14px;border-left:5px solid #18bc9c;background:#eefaf7;border-radius:4px",
        tags$span(style = "font-size:.78em;font-weight:700;letter-spacing:.05em;color:#128f76", "WHERE YOU ARE"), br(), "In Lesson 1 you saw the whole loop. Here you slow down on the model and the loss, and you move the line by hand."),
    fluidRow(
      column(4,
        h4("A model is a function with knobs"),
        card(p(tags$b("Practical example:"), " predict the price of a flat from its floor area (its size in m²). The 30 dots are flats that were sold (fictional data)."),
             p("The model is a straight line. It has two parameters: the weight \\(w\\) (price added per m²) and the bias \\(b\\) (the price at 0 m²). You are the optimiser in this lesson.")),
        sliderInput("w2", "Weight w (thousand € per m²)", 0, 8, 1.5, step = 0.1, width = "100%"),
        sliderInput("b2", "Bias b (thousand €)", -100, 300, 200, step = 5, width = "100%"),
        checkboxInput("show_res", "Show the errors (vertical bars)", TRUE),
        actionButton("best2", "Set the best line", class = "btn-primary btn-sm"),
        br(), br(),
        try_this(tags$li("Move w and b until the loss is below 1,500."),
                 tags$li("Watch the red dot on the loss curve: the lowest point of the curve is the best w for your current b."),
                 tags$li("Press \"Set the best line\" and compare with your own setting."))),
      column(8,
        uiOutput("loss2"),
        plotOutput("fit2", height = 340),
        plotOutput("curve2", height = 240),
        card(tags$b("The mathematics"),
             p("$$\\hat{y}_i = w\\,x_i + b \\qquad\\qquad L(w,b)=\\frac{1}{n}\\sum_{i=1}^{n}\\left(\\hat{y}_i-y_i\\right)^2$$"),
             p("\\(L\\) is the mean squared error. Each vertical bar is one error \\(\\hat{y}_i-y_i\\). Squaring makes every error positive and penalises a large error more than several small ones.")))
    ),
    lesson_summary(
      p(style = "margin:4px 0 6px 0", tags$b("What is being adjusted."), " A model is a formula with adjustable numbers. Here: price = w × floor area + b."),
      tags$ul(style = "margin-bottom:6px",
              tags$li("You move w and b by hand on the 30 flats and watch the loss change."),
              tags$li("The best line is price = 4.1 × floor area + 50. Its loss is 660."),
              tags$li("The typical error is the square root of the loss: √660 is about 26 thousand € per flat. No straight line passes through all 30 flats, so the loss cannot reach 0.")),
      p(style = "margin-bottom:0", tags$b("In one line:"), " Lesson 2 is the thing the loop adjusts."))),

  # --------------------------------------------------------------- Lesson 3
  tabPanel("3 · Learning",
    div(style = "margin:0 0 14px 0;padding:8px 14px;border-left:5px solid #18bc9c;background:#eefaf7;border-radius:4px",
        tags$span(style = "font-size:.78em;font-weight:700;letter-spacing:.05em;color:#128f76", "WHERE YOU ARE"), br(), "In Lesson 2 you found the line by hand. Here the machine does it by itself, and you see what happens when its steps are too big or too small."),
    fluidRow(
      column(4,
        h4("Learning is rolling downhill"),
        card(p("In Lesson 2 you searched for the best line by hand. ", tags$b("Gradient descent"), " does it automatically: at each step it computes the slope of the loss (the gradient) and moves the parameters a small distance in the downhill direction."),
             p(tags$b("One step"), " is one full turn of the loop of Lesson 1: predict, measure the loss, update w and b. The lesson takes 40 steps, and each one uses all 30 flats."),
             p("The map on the right shows the loss for every pair (w, b). Dark is low. The floor area is rescaled to mean 0 and standard deviation 1, a standard preparation called feature scaling.")),
        sliderInput("eta", "Learning rate η (size of each step)", 0.02, 1.1, 0.1, step = 0.02, width = "100%"),
        sliderInput("w0", "Starting weight w", -60, 340, -30, step = 10, width = "100%"),
        sliderInput("b0", "Starting bias b", 160, 560, 210, step = 10, width = "100%"),
        try_this(tags$li("Press Play with η = 0.1. The path heads straight for the minimum and the steps shrink as the slope flattens."),
                 tags$li("Set η = 0.9. The path jumps across the valley at each step and still converges."),
                 tags$li("Set η = 1.1. Every step overshoots by more than the last: training diverges."),
                 tags$li("Set η = 0.02. Training is stable and slow."))),
      column(8,
        fluidRow(column(3, br(), actionButton("gd_play", "▶ Play", class = "btn-success", width = "100%")),
                 column(9, sliderInput("gd_step", "Step (move by hand when paused)", 0, 40, 0, step = 1, width = "100%"))),
        fluidRow(column(6, plotOutput("gd_map", height = 330)), column(6, plotOutput("gd_fit", height = 330))),
        uiOutput("gd_text"),
        plotOutput("gd_loss", height = 200),
        card(tags$b("The mathematics"),
             p("$$\\frac{\\partial L}{\\partial w}=\\frac{2}{n}\\sum_i(\\hat{y}_i-y_i)\\,x_i \\qquad \\frac{\\partial L}{\\partial b}=\\frac{2}{n}\\sum_i(\\hat{y}_i-y_i)$$"),
             p("$$w \\leftarrow w-\\eta\\,\\frac{\\partial L}{\\partial w} \\qquad b \\leftarrow b-\\eta\\,\\frac{\\partial L}{\\partial b}$$"),
             p("The gradient points uphill, so the update subtracts it. Models with billions of parameters are trained with this same update rule. In practice each step uses a small random batch of the data (stochastic gradient descent), and refined versions of the rule, such as Adam, are the standard.")))
    ),
    lesson_summary(
      p(style = "margin:4px 0 6px 0", tags$b("How the machine adjusts it by itself."), " Gradient descent does automatically what you did by hand in Lesson 2."),
      tags$ul(style = "margin-bottom:6px",
              tags$li("With the starting values of this page (w = −30, b = 210, learning rate η = 0.1), it starts from a poor line and takes 40 steps."),
              tags$li("Each step is one full turn of the loop of Lesson 1, on all 30 flats. The learning rate η sets the size of each step."),
              tags$li("The yellow point walks down the loss map to w = 140.64 and b = 359.85, where the loss is 660."),
              tags$li("These values of w and b differ from those of Lesson 2 because Lesson 3 rescales the floor area. Converted back to m², the line is price = 4.1 × floor area + 49.3. Lesson 2 shows it rounded to 4.1 and 50. It is the same line and the same loss.")),
      p(style = "margin-bottom:6px", tags$b("In one line:"), " Lesson 3 is the loop running by itself until the loss is minimal."),
      p(style = "margin-bottom:0;padding-top:6px;border-top:1px solid #d5dbe1", tags$b("Lessons 1 to 3 together:"), " Lesson 1 is the loop. Lesson 2 is the thing the loop adjusts. Lesson 3 is the loop running by itself."))),

  # --------------------------------------------------------------- Lesson 4
  tabPanel("4 · Deciding",
    fluidRow(
      column(4,
        h4("From a number to a decision: the neuron"),
        card(p(tags$b("Practical example:"), " a spam filter. Each dot is an email described by two numbers: how many links it contains and the percentage of its words written in CAPITALS (fictional data)."),
             p("The model computes a score \\(z\\), then squeezes it into a probability between 0 and 1 with the sigmoid function. This unit, weighted sum then squeeze, is one ", tags$b("artificial neuron"), "."),
             p("This model is called ", tags$b("logistic regression"), ". Despite its name, it is a classification method. It starts with the same weighted sum as the linear regression of Lessons 1 to 3, then adds the squeeze.")),
        sliderInput("lw1", "Weight on links, w₁", -3, 3, 0.2, step = 0.05, width = "100%"),
        sliderInput("lw2", "Weight on capitals, w₂", -1, 1, 0, step = 0.01, width = "100%"),
        sliderInput("lb", "Bias b", -12, 12, 0, step = 0.1, width = "100%"),
        actionButton("best4", "Set the trained values", class = "btn-primary btn-sm"),
        br(), br(),
        try_this(tags$li("Click anywhere on the chart to place a new email (the black diamond) and read its calculation."),
                 tags$li("Move the sliders to push the accuracy above 90%."),
                 tags$li("Press \"Set the trained values\": these are the parameters that minimise the cross-entropy loss, rounded to the slider steps."),
                 tags$li("The boundary is a straight line whatever the settings. Lesson 5 removes this limit."))),
      column(8,
        uiOutput("score4"),
        fluidRow(column(7, plotOutput("spam_plot", height = 360, click = "spam_click")),
                 column(5, plotOutput("sig_plot", height = 360))),
        uiOutput("calc4"),
        card(tags$b("The mathematics"),
             p("$$z=w_1x_1+w_2x_2+b \\qquad p=\\sigma(z)=\\frac{1}{1+e^{-z}}$$"),
             p("$$L=-\\frac{1}{n}\\sum_i\\Big[y_i\\log p_i+(1-y_i)\\log(1-p_i)\\Big]$$"),
             p("\\(p\\) is the predicted probability of spam; \\(y_i\\) is 1 for spam and 0 otherwise. \\(L\\) is the cross-entropy loss: it is large when the model gives a low probability to the true answer. The decision boundary is the line where \\(z=0\\), that is \\(p=0.5\\).")))
    ),
    lesson_summary(
      p(style = "margin:4px 0 6px 0", tags$b("From a number to a decision."), " The model no longer predicts a quantity, it classifies. This model is called logistic regression."),
      tags$ul(style = "margin-bottom:6px",
              tags$li("Example: a spam filter on 90 emails, each described by its number of links and its percentage of capitals."),
              tags$li("It computes a weighted sum, as linear regression does, then the sigmoid squeezes it into a probability between 0 and 1."),
              tags$li("This unit, weighted sum then squeeze, is one artificial neuron. The loss is the cross-entropy."),
              tags$li("The boundary between spam and normal is always a straight line.")),
      p(style = "margin-bottom:0", tags$b("In one line:"), " Lesson 4 is logistic regression: one neuron turns a score into a decision."))),

  # --------------------------------------------------------------- Lesson 5
  tabPanel("5 · Neural networks",
    fluidRow(
      column(4,
        h4("Many neurons, wired together"),
        card(p("One neuron draws one straight boundary. A ", tags$b("neural network"), " feeds the inputs to several neurons (the hidden layer) and feeds their outputs to a final neuron. Each hidden neuron draws one soft straight boundary; the output neuron combines them into a curved one."),
             p(tags$b("Practical example:"), " machine monitoring. A machine is healthy (blue) when its temperature and its vibration are both close to normal, the centre of the chart, and faulty (orange) otherwise. No straight line separates the two groups.")),
        selectInput("nn_data", "Data", c("Machine monitoring (ring)" = "ring", "Opposite corners (XOR)" = "xor", "Two crescents" = "moons")),
        sliderInput("nn_h", "Hidden neurons", 1, 8, 4, step = 1, width = "100%"),
        actionButton("nn_train", "Train a new network", class = "btn-primary btn-sm"),
        br(), br(),
        try_this(tags$li("Press Play and watch the boundary bend into shape while the loss falls."),
                 tags$li("Set hidden neurons to 1 and train: the boundary is exactly one straight line. With 2 neurons the network combines two straight edges, which cannot close a region. With 3 or more it has enough edges to enclose the centre."),
                 tags$li("Click on the left chart to choose an input and follow its numbers through the network diagram."),
                 tags$li("Train again with 3 neurons several times. The starting weights are random, so each run ends differently, and some runs stop at a poor solution. Gradient descent finds a low point of the loss, not always the lowest."))),
      column(8,
        fluidRow(column(3, br(), actionButton("nn_play", "▶ Play", class = "btn-success", width = "100%")),
                 column(9, sliderInput("nn_frame", "Training progress (move by hand when paused)", 0, 60, 0, step = 1, width = "100%"))),
        fluidRow(column(6, plotOutput("nn_surface", height = 350, click = "nn_click")),
                 column(6, plotOutput("nn_diagram", height = 350))),
        plotOutput("nn_loss", height = 190),
        card(tags$b("The mathematics"),
             p("$$h_j=\\tanh\\!\\Big(\\sum_k W^{(1)}_{jk}x_k+b^{(1)}_j\\Big) \\qquad p=\\sigma\\!\\Big(\\sum_j W^{(2)}_j h_j+b^{(2)}\\Big)$$"),
             p("Training is the gradient descent of Lesson 3 on the cross-entropy loss of Lesson 4. The gradient for every weight is computed by ", tags$b("backpropagation"), ", which is the chain rule applied from the output back to the input:"),
             p("$$\\frac{\\partial L}{\\partial W^{(2)}_j}=\\frac{1}{n}\\sum_i (p_i-y_i)\\,h_{ij} \\qquad \\frac{\\partial L}{\\partial W^{(1)}_{jk}}=\\frac{1}{n}\\sum_i (p_i-y_i)\\,W^{(2)}_j\\,(1-h_{ij}^2)\\,x_{ik}$$"),
             p("This network has at most 33 parameters. Image and language models are trained by the same method, backpropagation, with many more layers and billions of parameters.")))
    ),
    lesson_summary(
      p(style = "margin:4px 0 6px 0", tags$b("Many neurons, wired together."), " One neuron draws one straight boundary. A network combines several into a curved one."),
      tags$ul(style = "margin-bottom:6px",
              tags$li("The inputs go to several hidden neurons, and a final neuron combines their outputs."),
              tags$li("Example: machine monitoring, where no straight line separates healthy from faulty."),
              tags$li("Training is the gradient descent of Lesson 3 on the cross-entropy loss of Lesson 4. The gradients are computed by backpropagation."),
              tags$li("The starting weights are random, so two runs end differently. Gradient descent finds a low point of the loss, not always the lowest.")),
      p(style = "margin-bottom:0", tags$b("In one line:"), " Lesson 5 is several neurons bending the boundary."))),

  # --------------------------------------------------------------- Lesson 6
  tabPanel("6 · Generalising",
    fluidRow(
      column(4,
        h4("Memorising is not learning"),
        card(p(tags$b("Practical example:"), " 15 noisy sensor readings taken over one cycle of a process (fictional data). The dashed curve is the true signal, which the model never sees."),
             p("The model is a polynomial. Its degree sets its flexibility: degree 1 is a straight line, degree 12 has 13 parameters for 15 points."),
             p("The model is fitted on the 15 ", tags$b("training"), " points and judged on 100 ", tags$b("test"), " points it has never seen.")),
        actionButton("deg_play", "▶ Play", class = "btn-success"),
        sliderInput("deg", "Polynomial degree (move by hand when paused)", 1, 12, 1, step = 1, width = "100%"),
        checkboxInput("show_test", "Show the test points", FALSE),
        actionButton("resample", "Draw a new sample", class = "btn-primary btn-sm"),
        br(), br(),
        try_this(tags$li("Press Play. The training error falls at every degree. The test error falls, then rises."),
                 tags$li("Degree 1 misses the shape: this is underfitting."),
                 tags$li("Degree 12 passes close to every training point and swings between them: this is overfitting."),
                 tags$li("At degree 12, press \"Draw a new sample\" several times. The fitted curve changes far more from one sample to the next than it does at degree 3."))),
      column(8,
        plotOutput("fit6", height = 340),
        plotOutput("err6", height = 260),
        div(style = "background:#ffffff;border:1px solid #d5dbe1;border-left:5px solid #18bc9c;border-radius:8px;padding:14px 16px;margin-bottom:14px;overflow-x:auto",
            tags$b("In plain words: what this lesson shows"),
            p(style = "margin-top:8px", "A pupil prepares for an exam with 15 exercises done in class. There are two ways to succeed on these 15 exercises: understand the method, or learn the 15 answers by heart. Only the exam, made of new exercises, tells the two apart."),
            tags$ul(tags$li(tags$b("The 15 class exercises"), " are the 15 training points (the dark dots)."),
                    tags$li(tags$b("The exam"), " is the 100 test points, which the model has never seen."),
                    tags$li(tags$b("The method"), " is the true signal (the dashed curve)."),
                    tags$li(tags$b("Learning by heart"), " is following every training point, noise included.")),
            p(tags$b("The goal is a small error on new data."), " The error on the training data is only the means: it is the one thing training can act on, because the new data is not available yet."),
            tags$b("The four possible cases"),
            HTML('<table style="border-collapse:collapse;width:100%;font-size:.95em;margin:4px 0 12px 0"><tr><th style="padding:5px 9px;border:1px solid #d5dbe1;background:#2c3e50;color:#fff;text-align:left">Error on the training data</th><th style="padding:5px 9px;border:1px solid #d5dbe1;background:#2c3e50;color:#fff;text-align:left">Error on new data</th><th style="padding:5px 9px;border:1px solid #d5dbe1;background:#2c3e50;color:#fff;text-align:left">Name</th><th style="padding:5px 9px;border:1px solid #d5dbe1;background:#2c3e50;color:#fff;text-align:left">The pupil</th><th style="padding:5px 9px;border:1px solid #d5dbe1;background:#2c3e50;color:#fff;text-align:left">On this page</th></tr><tr><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">High</td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">High</td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top"><b>Underfitting</b></td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">has not understood the method</td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">Degree 1</td></tr><tr><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">Low</td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">Low</td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top"><b>The target</b></td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">has understood the method</td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">Where the orange line is lowest: most often degrees 3 to 5</td></tr><tr><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">Very low</td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">High</td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top"><b>Overfitting</b></td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">has learned the 15 answers by heart</td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">Degree 12</td></tr><tr><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">High</td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">Low</td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top"><b>Does not happen as a rule</b></td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">would fail the class exercises and pass the exam</td><td style="padding:5px 9px;border:1px solid #d5dbe1;vertical-align:top">Nowhere</td></tr></table>'),
            p("With only 15 training points, chance plays a part. At degree 1 the training error can be a little above the test error. Both are high, so it is still underfitting."),
            tags$b("What to remember"),
            tags$ul(style = "margin-bottom:0",
                    tags$li("A small error on the training data is necessary. It is not sufficient."),
                    tags$li("The right model is the one with the smallest error on new data, not the one with the smallest error on the training data."),
                    tags$li("More flexible is not always better."),
                    tags$li("When someone writes \"our model is 99% accurate\", ask: measured on which data? The data it was trained on, or new data?"))),
        card(tags$b("The mathematics"),
             p("$$\\hat{y}=\\theta_0+\\theta_1x+\\theta_2x^2+\\dots+\\theta_dx^d$$"),
             p("$$L_{\\text{train}}=\\frac{1}{n}\\sum_{i\\in\\text{train}}(\\hat{y}_i-y_i)^2 \\qquad L_{\\text{test}}=\\frac{1}{m}\\sum_{i\\in\\text{test}}(\\hat{y}_i-y_i)^2$$"),
             p("Training minimises \\(L_{\\text{train}}\\). The quantity of interest is \\(L_{\\text{test}}\\), the error on new data. This is why every serious AI result is reported on held-out data.")))
    ),
    lesson_summary(
      p(style = "margin:4px 0 6px 0", tags$b("Memorising is not learning."), " A model is fitted on 15 training points and judged on 100 test points it has never seen."),
      tags$ul(style = "margin-bottom:6px",
              tags$li("As the model becomes more flexible, the training error keeps falling. The test error falls, then rises."),
              tags$li("Too rigid: the model misses the shape. This is underfitting."),
              tags$li("Too flexible: the model follows the noise of the training points. This is overfitting."),
              tags$li("The error that matters is the error on new data.")),
      p(style = "margin-bottom:0", tags$b("In one line:"), " Lesson 6 is judging a model on data it has never seen."))),

  # --------------------------------------------------------------- Lesson 7
  tabPanel("7 · Language models",
    fluidRow(
      column(4,
        h4("Predicting the next word"),
        card(p("A language model does one thing: given the text so far, it outputs a probability for every possible next word. To write, it picks one word from these probabilities, appends it, and repeats."),
             p("The model in this lesson is the simplest one possible. It read 26 short sentences and counted which word follows which. It looks only at the last word.")),
        selectInput("start_word", "First word", vocab, selected = "the"),
        sliderInput("temp", "Temperature T", 0.1, 3, 1, step = 0.1, width = "100%"),
        actionButton("gen1", "Add 1 word", class = "btn-primary btn-sm"),
        actionButton("gen10", "Write 10 words ▶", class = "btn-primary btn-sm"),
        actionButton("gen_reset", "Reset", class = "btn-secondary btn-sm"),
        br(), br(),
        try_this(tags$li("Press \"Write 10 words\" several times. The model writes sentences that are absent from its training text, for example \"the customer read the loan.\""),
                 tags$li("Set T = 0.1 and write again. The model picks the most probable word almost every time and repeats itself."),
                 tags$li("Set T = 3. Rare words are picked more often and the text becomes more varied."),
                 tags$li("Look for a sentence that is grammatical and false or absurd. The model scores probability, not truth."))),
      column(8,
        uiOutput("lm_sentence"),
        plotOutput("lm_bars", height = 340),
        card(tags$b("The mathematics"),
             p("$$P(\\text{next}=v\\mid \\text{last}=u)=\\frac{\\text{count}(u,v)}{\\text{count}(u)} \\qquad P_T(v)=\\frac{P(v)^{1/T}}{\\sum_{v'}P(v')^{1/T}}$$"),
             p("The second formula is the temperature rule. It is the softmax function applied to \\(\\log P(v)/T\\).")),
        card(tags$b("From this toy to a large language model"),
             tags$ul(tags$li(tags$b("Identical:"), " the output is a probability for each possible next token, one token is sampled, and the loop repeats. Temperature works as shown here."),
                     tags$li(tags$b("Different:"), " the probabilities come from a neural network (a transformer) with billions of parameters, not from a table of counts."),
                     tags$li(tags$b("Different:"), " the network reads all the preceding text that fits in its context window, thousands of tokens or more, not only the last word."),
                     tags$li(tags$b("Different:"), " a token is a word or a piece of a word, and the training text contains billions of words."),
                     tags$li(tags$b("Identical:"), " training is the gradient descent of Lesson 3 on the cross-entropy loss of Lesson 4, where the correct answer is the token that really came next in the training text."))))
    ),
    lesson_summary(
      p(style = "margin:4px 0 6px 0", tags$b("Predicting the next word."), " A language model gives a probability to every possible next word, picks one, appends it and repeats."),
      tags$ul(style = "margin-bottom:6px",
              tags$li("The model here counted which word follows which in 26 short sentences. It looks only at the last word."),
              tags$li("Temperature sets how often rare words are picked."),
              tags$li("The model scores probability, not truth."),
              tags$li("A large language model does the same thing with a neural network of billions of parameters instead of a table of counts.")),
      p(style = "margin-bottom:0", tags$b("In one line:"), " Lesson 7 is a model that predicts the next word."))),

  # --------------------------------------------------------------- Lesson 8
  tabPanel("8 · AI agents",
    fluidRow(
      column(4,
        h4("An agent is a model in a loop, with tools"),
        card(p("A language model alone only writes text (Lesson 7). An ", tags$b("AI agent"), " is built by adding three things around it:"),
             tags$ul(tags$li(tags$b("Tools:"), " ordinary functions it is allowed to call: search a database, do a calculation, send a message."),
                     tags$li(tags$b("Memory:"), " the record of everything done and observed so far."),
                     tags$li(tags$b("A loop:"), " the model chooses an action, a program executes it, the result goes into the memory, and the model chooses again.")),
             p("The number of steps is not fixed in advance: the model decides at each turn whether to act again or to answer.")),
        card(p(tags$b("Practical example:"), " an assistant for a small online shop (fictional data). It has three tools: ", tags$code("check_stock"), ", ", tags$code("get_price"), " and ", tags$code("calculator"), ".")),
        selectInput("ag_item", "The customer wants", c("kettle", "toaster", "lamp")),
        sliderInput("ag_qty", "Quantity", 1, 10, 3, step = 1, width = "100%"),
        try_this(tags$li("Press Play and follow one turn of the loop: thought, action, observation."),
                 tags$li("Set the quantity to 8 kettles. The agent stops after one tool call: the path depends on what it observes."),
                 tags$li("Choose the toaster. The stock is 0."),
                 tags$li("Scroll down to the live code and change the agent itself. The diagram keeps running the original code; your edits show in the Result panel."))),
      column(8,
        fluidRow(column(3, br(), actionButton("ag_play", "▶ Play", class = "btn-success", width = "100%")),
                 column(9, sliderInput("ag_step", "Event (move by hand when paused)", 0, 11, 0, step = 1, width = "100%"))),
        plotOutput("ag_diagram", height = "auto"),
        uiOutput("ag_log"),
        card(tags$b("The mathematics"),
             p("$$a_t=\\pi(g,\\,m_t) \\qquad o_t=\\text{tool}_{a_t}(\\text{input}_t) \\qquad m_{t+1}=m_t\\cup\\{(a_t,o_t)\\}$$"),
             p("\\(g\\) is the goal, \\(m_t\\) the memory at step \\(t\\), \\(a_t\\) the action chosen and \\(o_t\\) the observation returned by the tool. \\(\\pi\\) is the policy: the function that chooses the action. In an AI agent, \\(\\pi\\) is the language model. The loop ends when \\(a_t\\) is \"finish\" or when \\(t\\) reaches the step limit.")),
        card(tags$b("What is real here and what is a stand-in"),
             p("This app runs offline, without a language model. The loop, the tools and the memory are real code. The ", tags$b("brain"), " is a stand-in: five hand-written rules. In a real agent, the brain is one call to a language model, which receives the goal and the memory as text and writes the name of the next tool. That flexibility is the reason agents exist, and also the reason they make mistakes that rules do not.")))
    ),
    hr(),
    code_panel("ag", "Live code: build the agent yourself", "Live code: change the agent and see the result",
               "This is the complete agent: %d lines of R. Edit it: the result on the right updates one second after you stop typing.",
               "This is the complete agent: %d lines of R. Choose a change: the changed lines appear in colour and the result on the right updates.",
               AGENT_CODE, AGENT_EXERCISES,
               try_this(tags$li("Last line: change ", tags$code("quantity = 3"), " to ", tags$code("quantity = 9"), "."),
                 tags$li("Section 1: change the price of the kettle and watch the total."),
                 tags$li("Replace the last line by ", tags$code("agent(goal = list(item = \"kettle\", quantity = 3), max_steps = 2)"), ". The agent is stopped before it finishes: the step limit is the safety brake of every agent."),
                 tags$li("Section 2: delete the ", tags$code("get_price"), " line. The agent fails when it calls a tool it does not have."),
                 tags$li("Section 3: change a thought or an answer text."))),
    lesson_summary(
      p(style = "margin:4px 0 6px 0", tags$b("A model in a loop, with tools."), " An agent is a language model plus three things: tools, memory and a loop."),
      tags$ul(style = "margin-bottom:6px",
              tags$li("The model chooses an action, a program executes it, the result goes into the memory, and the model chooses again."),
              tags$li("Example: an assistant for a small online shop, with three tools."),
              tags$li("The number of steps is not fixed in advance. A step limit is the safety brake."),
              tags$li("In this app the brain is a stand-in: five hand-written rules. In a real agent it is one call to a language model.")),
      p(style = "margin-bottom:0", tags$b("In one line:"), " Lesson 8 is a language model that acts, in a loop."))),

  # --------------------------------------------------------------- Lesson 9
  tabPanel("9 · RAG",
    fluidRow(
      column(4,
        h4("RAG: look it up first, then answer"),
        card(p("A language model knows only what was in its training text. Your company's handbook, yesterday's news and your own files are absent from it."),
             p(tags$b("Retrieval-augmented generation (RAG)"), " solves this without retraining the model:"),
             tags$ol(tags$li(tags$b("Retrieve:"), " search your documents for the passages closest to the question."),
                     tags$li(tags$b("Augment:"), " paste these passages into the prompt, next to the question."),
                     tags$li(tags$b("Generate:"), " the model writes its answer from the passages and cites them."))),
        card(p(tags$b("Practical example:"), " the staff handbook of a company, 8 short passages (fictional). Ask it a question.")),
        selectInput("rag_example", "Choose a question", c(
          "How many days of holiday do I get?", "Can I work from home?", "When are travel expenses refunded?",
          "What is the training budget?", "What time does the office open?",
          "How much vacation do I have?", "Who won the football match yesterday?")),
        textInput("rag_q", "or type your own", "How many days of holiday do I get?", width = "100%"),
        sliderInput("rag_k", "Passages to retrieve (k)", 1, 3, 2, step = 1, width = "100%"),
        try_this(tags$li("Press Play to follow the six stages."),
                 tags$li("Ask about the training budget, then about the office hours: a different passage wins each time."),
                 tags$li("Ask \"Who won the football match yesterday?\". No passage matches, and the system says so. Without this check a model produces an invented answer."),
                 tags$li("Ask \"How much vacation do I have?\". The search fails, because this retriever compares words and \"vacation\" is not the word \"holiday\". Real systems use vectors that encode meaning, which solves this case."))),
      column(8,
        fluidRow(column(3, br(), actionButton("rag_play", "▶ Play", class = "btn-success", width = "100%")),
                 column(9, sliderInput("rag_stage", "Stage (move by hand when paused)", 1, 6, 6, step = 1, width = "100%"))),
        plotOutput("rag_diagram", height = "auto"),
        uiOutput("rag_msg"),
        plotOutput("rag_bars", height = 300),
        uiOutput("rag_prompt"),
        card(tags$b("The mathematics"),
             p("$$w_{t,d}=\\text{tf}_{t,d}\\times\\Big(\\ln\\frac{N+1}{\\text{df}_t+1}+1\\Big) \\qquad \\text{sim}(q,d)=\\frac{q\\cdot d}{\\lVert q\\rVert\\,\\lVert d\\rVert}$$"),
             p("Each text becomes a vector with one number per vocabulary word. \\(\\text{tf}_{t,d}\\) counts word \\(t\\) in text \\(d\\); \\(\\text{df}_t\\) is the number of passages containing \\(t\\); \\(N\\) is the number of passages. A rare word weighs more than a common one. The cosine similarity is 1 when two vectors point in the same direction and 0 when the texts share no word.")),
        card(tags$b("What is real here and what is a stand-in"),
             tags$ul(tags$li(tags$b("Real:"), " the pipeline, the vectors and the cosine similarity are computed live on your question."),
                     tags$li(tags$b("Simplified:"), " the vectors count words (TF-IDF). Production systems use embeddings: vectors produced by a neural network, in which texts with close meanings have close vectors."),
                     tags$li(tags$b("Stand-in:"), " the final answer is written by a rule that copies the best passage. In a real system the prompt shown above is sent to a language model."),
                     tags$li(tags$b("Unchanged in every RAG system:"), " the model's parameters. Adding a document changes the answers at once, with no training."))))
    ),
    hr(),
    code_panel("rag", "Live code: build the RAG system yourself", "Live code: change the RAG system and see the result",
               "The complete system: %d lines of R. Edit it: the result updates one second after you stop typing.",
               "The complete system: %d lines of R. Choose a change: the changed lines appear in colour and the result on the right updates.",
               RAG_CODE, RAG_EXERCISES,
               try_this(tags$li("Section 7: change the question to ", tags$code("\"What is the training budget?\""), "."),
                 tags$li("Section 1: add a passage, for example ", tags$code("\"Canteen: lunch is served from 12:00 to 14:00.\""), " (put a comma after the passage before it). Then, in section 7, change the question to ", tags$code("\"When is lunch served?\""), ". The Result panel answers from a document added seconds ago. The question box and the diagram at the top of the page keep the original 8 passages."),
                 tags$li("Section 7: change ", tags$code("k = 2"), " to ", tags$code("k = 1"), " and read the prompt."),
                 tags$li("Section 1: change 25 days to 30 days. The answer follows the document."))),
    lesson_summary(
      p(style = "margin:4px 0 6px 0", tags$b("Look it up first, then answer."), " A language model knows only what was in its training text. RAG gives it documents to read."),
      tags$ul(style = "margin-bottom:6px",
              tags$li("Retrieve the passages closest to the question, paste them into the prompt, and generate the answer from them."),
              tags$li("Example: a staff handbook of 8 passages."),
              tags$li("Adding a document changes the answers at once, with no training."),
              tags$li("In this app the final answer is written by a rule that copies the best passage. In a real system the prompt is sent to a language model.")),
      p(style = "margin-bottom:0", tags$b("In one line:"), " Lesson 9 is giving the model documents to read before it answers."))),

  # -------------------------------------------------------------- Lesson 10
  tabPanel("10 · Myth or fact?",
    fluidRow(column(8, offset = 2,
      h4("Test what you now know"),
      p("Nine statements of the kind that circulate on social media. Judge each one, then read the explanation."),
      uiOutput("quiz_score"),
      lapply(seq_along(myths), function(i)
        card(tags$b(paste0(i, ". ", myths[[i]]$s)),
             radioButtons(paste0("q", i), NULL, c("Myth", "Fact"), selected = character(0), inline = TRUE),
             uiOutput(paste0("qa", i))))
    )),
    fluidRow(column(8, offset = 2, lesson_summary(
      p(style = "margin:4px 0 6px 0", tags$b("Test what you now know."), " Nine statements of the kind that circulate on social media. You judge each one, then read the explanation."),
      p(style = "margin-bottom:4px", tags$b("The ten lessons in one line each")),
      tags$ol(style = "margin-bottom:0",
              tags$li("The loop: data, predict, measure the loss, update."),
              tags$li("The model: the thing the loop adjusts."),
              tags$li("Learning: the loop running by itself until the loss is minimal."),
              tags$li("Deciding: logistic regression, one neuron that turns a score into a decision."),
              tags$li("Neural networks: several neurons bending the boundary."),
              tags$li("Generalising: a model is judged on data it has never seen."),
              tags$li("Language models: predicting the next word."),
              tags$li("AI agents: a language model that acts, in a loop."),
              tags$li("RAG: documents given to the model to read before it answers."),
              tags$li("Myth or fact: you check your understanding."))))))
)

# =============================================================================
# SERVER
# =============================================================================
server <- function(input, output, session) {

  # A play/pause controller. The server advances one frame only after the previous
  # frame has been drawn and a short gap has passed, so the animation never falls
  # behind on a slow computer and a click on Pause is handled within one frame.
  # The slider is for moving by hand; it is synchronised when the animation stops.
  player <- function(slider, button, max, gap, min = 0, start = min, restart = FALSE) {
    mx <- function() if (is.function(max)) max() else max
    frame <- reactiveVal(start); playing <- reactiveVal(FALSE); tick <- reactiveVal(0)
    run_id <- 0; paused_by_user <- FALSE; target <- NULL
    last <- function() if (is.null(target)) mx() else target
    stop_play <- function() { run_id <<- run_id + 1; target <<- NULL; playing(FALSE); updateSliderInput(session, slider, value = frame()) }
    observeEvent(input[[button]], {
      if (playing()) { stop_play(); paused_by_user <<- TRUE }
      else {
        if (frame() >= mx() || (restart && !paused_by_user)) frame(min)
        paused_by_user <<- FALSE; run_id <<- run_id + 1; playing(TRUE)
      }
    })
    observeEvent(input[[slider]], if (!playing()) frame(input[[slider]]))
    observe({
      req(playing()); tick()
      isolate(if (frame() >= last()) stop_play() else frame(frame() + 1))
      # The next frame is requested only after this one has reached the browser, and
      # after a gap in which the server is free to handle clicks (Pause, sliders, tabs).
      id <- run_id
      session$onFlushed(function() later::later(function() if (id == run_id) tick(isolate(tick()) + 1), gap / 1000), once = TRUE)
    })
    observe(updateActionButton(session, button,
      label = if (playing()) sprintf("⏸ Pause · %d/%d", frame(), mx()) else "▶ Play"))
    list(frame = frame, playing = playing, forget_pause = function() paused_by_user <<- FALSE,
         run = function(from, to) { run_id <<- run_id + 1; target <<- to; frame(from); playing(TRUE); tick(isolate(tick()) + 1) },   # play the frames from..to once
         reset = function() { run_id <<- run_id + 1; playing(FALSE); frame(min); updateSliderInput(session, slider, value = min) })
  }

  # ---------------------------------------------------------------- Lesson 1
  lp <- player("loop_step", "loop_play", 4, 2500, min = 1)
  output$loop_plot <- renderPlot({
    k <- lp$frame()
    b <- data.frame(x = c(0, 1.5, 0, -1.5), y = c(1, 0, -1, 0), id = 1:4,
                    lab = c("1  DATA\nflat: 80 m²\ntrue price: 390", "2  MODEL PREDICTS\nprediction = w·x + b",
                            "3  LOSS\nhow wrong?", "4  UPDATE\nchange w to\nreduce the loss"))
    ar <- data.frame(x = c(0.55, 1.5, -0.55, -1.5), y = c(1, -0.35, -1, 0.35),
                     xe = c(1.5, 0.55, -1.5, -0.55), ye = c(0.35, -1, -0.35, 1), id = c(1, 2, 3, 4))
    ggplot() +
      scale_fill_manual(values = c(`FALSE` = "#eef2f7", `TRUE` = BLUE)) +
      scale_colour_manual(values = c(`FALSE` = "#33415c", `TRUE` = "white")) +
      geom_curve(data = ar[ar$id == k, ], aes(x, y, xend = xe, yend = ye), colour = ORANGE, linewidth = 1.6,
                 curvature = -0.25, arrow = arrow(length = unit(0.14, "inches"), type = "closed")) +
      geom_curve(data = ar[ar$id != k, ], aes(x, y, xend = xe, yend = ye), colour = "#9aa5b8", linewidth = 0.7,
                 curvature = -0.25, arrow = arrow(length = unit(0.14, "inches"), type = "closed")) +
      geom_label(data = b, aes(x, y, label = lab, fill = id == k, colour = id == k), size = 4.6, fontface = "bold",
                 label.padding = unit(0.7, "lines"), label.r = unit(0.5, "lines"), lineheight = 1, show.legend = FALSE) +
      xlim(-2.4, 2.4) + ylim(-1.5, 1.5) + theme_void()
  })
  output$loop_text <- renderUI({
    txt <- c(
      "<b>Stage 1. Data.</b> One example: a flat of \\(x = 80\\) m² that sold for \\(y = 390\\) thousand €.",
      "<b>Stage 2. Prediction.</b> The model starts with \\(w = 3\\) and \\(b = 50\\). It predicts \\(\\hat{y} = 3 \\times 80 + 50 = 290\\).",
      "<b>Stage 3. Loss.</b> The error is \\(290 - 390 = -100\\). The loss is its square: \\(L = (-100)^2 = 10{,}000\\).",
      "<b>Stage 4. Update.</b> The slope of the loss with respect to \\(w\\) is \\(2 \\times (-100) \\times 80 = -16{,}000\\). It is negative, so raising \\(w\\) lowers the loss. With learning rate \\(\\eta = 0.00001\\): \\(w = 3 - 0.00001 \\times (-16{,}000) = 3.16\\). The prediction becomes \\(3.16 \\times 80 + 50 = 302.8\\), closer to 390. The loop starts again.")
    withMathJax(card(HTML(txt[lp$frame()])))
  })

  # ---------------------------------------------------------------- Lesson 2
  observeEvent(input$best2, {
    updateSliderInput(session, "w2", value = as.numeric(round(best_raw[2], 1)))
    updateSliderInput(session, "b2", value = as.numeric(round(best_raw[1] / 5) * 5))
  })
  output$loss2 <- renderUI({
    L <- mse_raw(input$w2, input$b2)
    card(HTML(sprintf("<span style='font-size:1.25em'>Loss (mean squared error): <b style='color:%s'>%s</b></span> &nbsp; Typical error: <b>%s thousand €</b> &nbsp; (lowest possible loss: %s)",
                      ifelse(L < 1500, "#1a9850", "#d73027"), format(round(L), big.mark = ","),
                      format(round(sqrt(L)), big.mark = ","), format(round(mse_raw(best_raw[2], best_raw[1])), big.mark = ","))))
  })
  output$fit2 <- renderPlot({
    d <- house; d$pred <- input$w2 * d$size + input$b2
    g <- ggplot(d, aes(size, price))
    if (input$show_res) g <- g + geom_segment(aes(xend = size, yend = pred), colour = ORANGE, linewidth = 0.8)
    g + geom_abline(slope = input$w2, intercept = input$b2, colour = BLUE, linewidth = 1.3) +
      geom_point(size = 3, colour = "#33415c") +
      coord_cartesian(xlim = c(25, 155), ylim = c(0, 800)) +
      labs(title = sprintf("Model: price = %.1f × floor area %s %.0f", input$w2, ifelse(input$b2 < 0, "-", "+"), abs(input$b2)),
           x = "Floor area (m²)", y = "Price (thousand €)")
  })
  output$curve2 <- renderPlot({
    ws <- seq(0, 8, 0.05)
    d <- data.frame(w = ws, L = sapply(ws, mse_raw, b = input$b2))
    ggplot(d, aes(w, L)) + geom_line(colour = GREY, linewidth = 1) +
      annotate("point", x = input$w2, y = mse_raw(input$w2, input$b2), colour = "#d73027", size = 5) +
      scale_y_log10(labels = function(x) format(x, big.mark = ",", scientific = FALSE)) +
      labs(title = sprintf("Loss for every value of w (with b fixed at %.0f)", input$b2),
           x = "Weight w", y = "Loss (log scale)")
  })

  # ---------------------------------------------------------------- Lesson 3
  path <- reactive(gd_path(input$w0, input$b0, input$eta))
  gd <- player("gd_step", "gd_play", 40, 200)
  observeEvent(list(input$eta, input$w0, input$b0), gd$reset(), ignoreInit = TRUE)
  output$gd_map <- renderPlot({
    p <- path()[1:(gd$frame() + 1), ]
    ggplot(surf, aes(w, b)) +
      geom_raster(aes(fill = sqrt(loss)), interpolate = TRUE, show.legend = FALSE) +
      geom_contour(aes(z = sqrt(loss)), colour = "white", alpha = 0.45, bins = 9) +
      scale_fill_gradient(low = "#12355b", high = "#e6eef8") +
      annotate("point", x = best_std[2], y = best_std[1], shape = 4, size = 4, stroke = 1.5, colour = "white") +
      (if (nrow(p) > 1) geom_path(data = p, colour = ORANGE, linewidth = 1)) +
      geom_point(data = p, colour = ORANGE, size = 1.8) +
      geom_point(data = p[nrow(p), ], colour = "#ffd166", size = 5) +
      coord_cartesian(xlim = range(surf$w), ylim = range(surf$b), expand = FALSE) +
      labs(title = "Loss map (dark = low, × = minimum)", x = "Weight w", y = "Bias b")
  })
  output$gd_fit <- renderPlot({
    p <- path()[gd$frame() + 1, ]
    ggplot(house, aes(xs, price)) + geom_point(size = 2.6, colour = "#33415c") +
      geom_abline(slope = p$w, intercept = p$b, colour = BLUE, linewidth = 1.3) +
      coord_cartesian(ylim = c(0, 800)) +
      labs(title = sprintf("The line at step %d", p$step), x = "Floor area (rescaled)", y = "Price (thousand €)")
  })
  output$gd_text <- renderUI({
    p <- path()[gd$frame() + 1, ]; f <- function(x) format(round(x, 2), big.mark = ",", nsmall = 2)
    # the "Next" line is computed from the rounded numbers on screen, so the arithmetic shown is exact
    nw <- round(p$w, 2) - input$eta * round(p$gw, 2); nb <- round(p$b, 2) - input$eta * round(p$gb, 2)
    withMathJax(card(HTML(sprintf(
      "<b>Step %d.</b> &nbsp; \\(w = %s\\), \\(b = %s\\), loss \\(= %s\\).<br>Gradient: \\(\\partial L/\\partial w = %s\\), \\(\\partial L/\\partial b = %s\\).<br>Next: \\(w = %s - %.2f \\times (%s) = %s\\) &nbsp; and &nbsp; \\(b = %s - %.2f \\times (%s) = %s\\).",
      p$step, f(p$w), f(p$b), format(round(p$loss), big.mark = ","), f(p$gw), f(p$gb),
      f(p$w), input$eta, f(p$gw), f(nw), f(p$b), input$eta, f(p$gb), f(nb)))))
  })
  output$gd_loss <- renderPlot({
    p <- path()
    ggplot(p, aes(step, loss)) + geom_line(colour = GREY) +
      geom_point(data = p[gd$frame() + 1, ], colour = "#d73027", size = 4) +
      scale_y_log10(labels = function(x) format(x, big.mark = ",", scientific = FALSE)) +
      labs(title = "Loss at each step", x = "Step", y = "Loss (log scale)")
  })

  # ---------------------------------------------------------------- Lesson 4
  email <- reactiveVal(c(4, 12))
  observeEvent(input$spam_click, email(round(c(min(max(input$spam_click$x, 0), 10), min(max(input$spam_click$y, 0), 30)), 1)))
  observeEvent(input$best4, {
    updateSliderInput(session, "lw1", value = as.numeric(round(spam_fit[2] / 0.05) * 0.05))
    updateSliderInput(session, "lw2", value = as.numeric(round(spam_fit[3], 2)))
    updateSliderInput(session, "lb",  value = as.numeric(round(spam_fit[1], 1)))
  })
  spam_p <- reactive(sigmoid(input$lw1 * spam$links + input$lw2 * spam$caps + input$lb))
  output$score4 <- renderUI({
    p <- pmin(pmax(spam_p(), 1e-9), 1 - 1e-9)
    acc <- mean((p > 0.5) == (spam$y == 1)); ce <- -mean(spam$y * log(p) + (1 - spam$y) * log(1 - p))
    card(HTML(sprintf("<span style='font-size:1.25em'>Accuracy: <b style='color:%s'>%.0f%%</b> &nbsp; Cross-entropy loss: <b>%.3f</b></span>",
                      ifelse(acc > 0.9, "#1a9850", "#d73027"), 100 * acc, ce)))
  })
  output$spam_plot <- renderPlot({
    g <- spam_grid; g$p <- sigmoid(input$lw1 * g$links + input$lw2 * g$caps + input$lb)
    e <- email()
    pl <- ggplot(g, aes(links, caps)) +
      geom_raster(aes(fill = p), alpha = 0.55, interpolate = TRUE) +
      scale_fill_gradient2(low = BLUE, mid = "white", high = ORANGE, midpoint = 0.5, limits = c(0, 1), guide = "none") +
      geom_point(data = spam, aes(colour = factor(y)), size = 2.6) +
      scale_colour_manual(values = c(`0` = BLUE, `1` = ORANGE), labels = c("Normal", "Spam"), name = NULL) +
      annotate("point", x = e[1], y = e[2], shape = 23, size = 5, fill = "black", colour = "white", stroke = 1.2) +
      coord_cartesian(xlim = c(0, 10), ylim = c(0, 30), expand = FALSE) +
      labs(title = "Emails: orange area = high probability of spam", x = "Number of links (x1)", y = "Words in capitals, % (x2)")
    if (abs(input$lw2) > 1e-6)
      pl <- pl + geom_abline(slope = -input$lw1 / input$lw2, intercept = -input$lb / input$lw2, linewidth = 1, linetype = 2)
    else if (abs(input$lw1) > 1e-6)
      pl <- pl + geom_vline(xintercept = -input$lb / input$lw1, linewidth = 1, linetype = 2)
    pl
  })
  output$sig_plot <- renderPlot({
    e <- email(); z <- input$lw1 * e[1] + input$lw2 * e[2] + input$lb
    zc <- max(min(z, 8), -8); d <- data.frame(z = seq(-8, 8, 0.1)); d$p <- sigmoid(d$z)
    ggplot(d, aes(z, p)) + geom_line(linewidth = 1.2, colour = GREY) +
      geom_hline(yintercept = 0.5, linetype = 3) +
      annotate("segment", x = zc, xend = zc, y = 0, yend = sigmoid(z), colour = "black", linetype = 2) +
      annotate("segment", x = -8, xend = zc, y = sigmoid(z), yend = sigmoid(z), colour = "black", linetype = 2) +
      annotate("point", x = zc, y = sigmoid(z), shape = 23, size = 5, fill = "black", colour = "white") +
      labs(title = "The sigmoid: from score to probability", x = "Score z", y = "Probability of spam p")
  })
  output$calc4 <- renderUI({
    e <- email(); z <- input$lw1 * e[1] + input$lw2 * e[2] + input$lb; p <- sigmoid(z)
    withMathJax(card(HTML(sprintf(
      "<b>Your email ◆</b>: %.1f links, %.1f%% capitals.<br>\\(z = %.2f \\times %.1f + %.2f \\times %.1f + (%.1f) = %.3f\\) &nbsp;→&nbsp; \\(p = \\sigma(%.3f) = %.3f\\) &nbsp;→&nbsp; <b style='color:%s'>%s</b>",
      e[1], e[2], input$lw1, e[1], input$lw2, e[2], input$lb, z, z, p,
      ifelse(p > 0.5, ORANGE, BLUE), ifelse(p > 0.5, "classified as spam", "classified as normal")))))
  })

  # ---------------------------------------------------------------- Lesson 5
  nn_seed <- reactiveVal(1)
  nn <- eventReactive(list(input$nn_train, input$nn_data, input$nn_h), {
    nn_seed(nn_seed() + 1)
    train_nn(make_nn_data(pick_in(input$nn_data, c("ring", "xor", "moons"))), as.integer(round(num_in(input$nn_h, 1, 8, 4))), seed = isolate(nn_seed()))
  }, ignoreNULL = FALSE)
  nnp <- player("nn_frame", "nn_play", 60, 150)
  observeEvent(nn(), nnp$reset())
  nn_pt <- reactiveVal(c(0.2, 0.1))
  observeEvent(input$nn_click, nn_pt(c(input$nn_click$x, input$nn_click$y)))

  output$nn_surface <- renderPlot({
    m <- nn(); p <- m$snaps[[nnp$frame() + 1]]
    g <- nn_grid; g$p <- nn_forward(p, as.matrix(g))$p
    acc <- mean((nn_forward(p, as.matrix(m$d[, 1:2]))$p > 0.5) == (m$d$y == 1)); pt <- nn_pt()
    ggplot(g, aes(x1, x2)) +
      geom_raster(aes(fill = p), alpha = 0.6, interpolate = TRUE, show.legend = FALSE) +
      scale_fill_gradient2(low = ORANGE, mid = "white", high = BLUE, midpoint = 0.5, limits = c(0, 1)) +
      (if (min(g$p) < 0.5 && max(g$p) > 0.5) geom_contour(aes(z = p), breaks = 0.5, colour = "black", linewidth = 0.9)) +
      geom_point(data = m$d, aes(colour = factor(y)), size = 1.9, show.legend = FALSE) +
      scale_colour_manual(values = c(`0` = ORANGE, `1` = BLUE)) +
      annotate("point", x = pt[1], y = pt[2], shape = 23, size = 5, fill = "black", colour = "white", stroke = 1.2) +
      coord_cartesian(xlim = c(-1.5, 1.5), ylim = c(-1.5, 1.5), expand = FALSE) +
      labs(title = sprintf("Epoch %d · accuracy %.0f%%", m$epochs[nnp$frame() + 1], 100 * acc),
           x = if (input$nn_data == "ring") "x1 (temperature, rescaled)" else "x1",
           y = if (input$nn_data == "ring") "x2 (vibration, rescaled)" else "x2")
  })
  output$nn_diagram <- renderPlot({
    m <- nn(); p <- m$snaps[[nnp$frame() + 1]]; H <- length(p$b1); pt <- nn_pt()
    f <- nn_forward(p, matrix(pt, 1)); hy <- if (H == 1) 0 else seq(1, -1, length.out = H)
    nodes <- rbind(data.frame(x = 0, y = c(0.5, -0.5), val = pt, lab = sprintf("x%s\n%.2f", c("1", "2"), pt)),
                   data.frame(x = 1, y = hy, val = as.numeric(f$A1), lab = sprintf("%.2f", as.numeric(f$A1))),
                   data.frame(x = 2, y = 0, val = 2 * f$p - 1, lab = sprintf("p\n%.2f", f$p)))
    e1 <- expand.grid(j = 1:H, k = 1:2)
    edges <- rbind(data.frame(x = 0, y = c(0.5, -0.5)[e1$k], xe = 1, ye = hy[e1$j], w = p$W1[cbind(e1$j, e1$k)]),
                   data.frame(x = 1, y = hy, xe = 2, ye = 0, w = p$W2))
    ggplot() +
      geom_segment(data = edges, aes(x, y, xend = xe, yend = ye, colour = w > 0, linewidth = pmin(abs(w), 6)), alpha = 0.8, show.legend = FALSE) +
      scale_colour_manual(values = c(`TRUE` = BLUE, `FALSE` = ORANGE)) + scale_linewidth(range = c(0.2, 4.5), limits = c(0, 6)) +
      geom_point(data = nodes, aes(x, y, fill = val), shape = 21, size = 17, colour = "#33415c", stroke = 1, show.legend = FALSE) +
      scale_fill_gradient2(low = ORANGE, mid = "white", high = BLUE, midpoint = 0, limits = c(-1.6, 1.6), oob = scales::squish) +
      geom_text(data = nodes, aes(x, y, label = lab), size = 3.6, fontface = "bold", lineheight = 0.9) +
      annotate("text", x = 0:2, y = 1.32, label = c("Input", "Hidden layer", "Output"), fontface = "bold", size = 4.2) +
      xlim(-0.3, 2.3) + ylim(-1.25, 1.4) + theme_void() +
      labs(title = "The network for your point (black diamond)",
           caption = "Line thickness = size of the weight. Blue = positive, orange = negative.\nNumber in each circle = that neuron's output.") +
      theme(plot.title = element_text(face = "bold", size = 14), plot.caption = element_text(size = 10, hjust = 0.5))
  })
  output$nn_loss <- renderPlot({
    m <- nn(); d <- data.frame(epoch = m$epochs, loss = m$loss)
    ggplot(d, aes(epoch, loss)) + geom_line(colour = GREY, linewidth = 1) +
      geom_point(data = d[nnp$frame() + 1, ], colour = "#d73027", size = 4) +
      expand_limits(y = 0) + labs(title = "Cross-entropy loss during training", x = "Epoch (one pass over the data)", y = "Loss")
  })

  # ---------------------------------------------------------------- Lesson 6
  dg <- player("deg", "deg_play", 12, 1000, min = 1)
  fit_seed <- reactiveVal(3)
  observeEvent(input$resample, fit_seed(fit_seed() + 1))
  fd <- reactive(make_fit_data(fit_seed()))
  fits <- reactive({
    d <- fd()
    lapply(1:12, function(k) {
      m <- lm(y ~ poly(x, k), d$tr)
      list(m = m, tr = mean(resid(m)^2), te = mean((predict(m, d$te) - d$te$y)^2))
    })
  })
  output$fit6 <- renderPlot({
    d <- fd(); m <- fits()[[dg$frame()]]
    cv <- data.frame(x = seq(min(d$tr$x), max(d$tr$x), length.out = 400)); cv$y <- predict(m$m, cv)
    g <- ggplot(d$tr, aes(x, y)) + stat_function(fun = truth, linetype = 2, colour = GREY, linewidth = 0.9)
    if (input$show_test) g <- g + geom_point(data = d$te, colour = ORANGE, alpha = 0.45, size = 1.8)
    g + geom_line(data = cv, colour = BLUE, linewidth = 1.3) + geom_point(size = 3.2, colour = "#33415c") +
      coord_cartesian(xlim = c(0, 1), ylim = c(-2.2, 2.2)) +
      labs(title = sprintf("Degree %d · training error %s · test error %s", dg$frame(),
                           format(signif(m$tr, 2), scientific = FALSE),
                           format(signif(m$te, 3), big.mark = ",", scientific = FALSE)),
           x = "Time (one cycle)", y = "Sensor reading",
           caption = "Dark dots: training points. Blue: fitted model. Dashed: true signal. Orange: test points.")
  })
  output$err6 <- renderPlot({
    f <- fits()
    d <- rbind(data.frame(deg = 1:12, err = sapply(f, `[[`, "tr"), set = "Training error"),
               data.frame(deg = 1:12, err = sapply(f, `[[`, "te"), set = "Test error"))
    ggplot(d, aes(deg, err, colour = set)) + geom_line(linewidth = 1.1) + geom_point(size = 2) +
      geom_point(data = d[d$deg == dg$frame(), ], size = 5) +
      geom_vline(xintercept = dg$frame(), linetype = 3) +
      scale_colour_manual(values = c("Training error" = "#33415c", "Test error" = ORANGE), name = NULL) +
      scale_x_continuous(breaks = 1:12) +
      scale_y_log10(labels = function(x) format(x, scientific = FALSE, drop0trailing = TRUE)) +
      labs(title = "Error against flexibility", x = "Polynomial degree", y = "Mean squared error (log scale)")
  })

  # ---------------------------------------------------------------- Lesson 7
  sentence <- reactiveVal("the"); remaining <- reactiveVal(0)
  observeEvent(list(input$start_word, input$gen_reset), { remaining(0); sentence(input$start_word) })
  add_word <- function() {
    s <- sentence(); np <- next_probs(tail(s, 1), input$temp)
    sentence(c(s, sample(np$word, 1, prob = np$pt)))
  }
  observeEvent(input$gen1, add_word())
  observeEvent(input$gen10, remaining(10))
  observe({
    invalidateLater(450)
    isolate(if (remaining() > 0) { add_word(); remaining(remaining() - 1) })
  })
  output$lm_sentence <- renderUI({
    s <- sentence(); n <- length(s)
    txt <- paste(c(if (n > 1) s[-n], sprintf("<span style='background:%s;color:white;border-radius:5px;padding:1px 7px'>%s</span>", BLUE, s[n])), collapse = " ")
    card(tags$b("Text so far"), div(style = "font-size:1.3em;line-height:1.7;font-family:Georgia,serif;", HTML(gsub(" \\.", ".", txt))))
  })
  output$lm_bars <- renderPlot({
    last <- tail(sentence(), 1); np <- next_probs(last, input$temp)
    np$word <- reorder(np$word, np$pt)
    ggplot(np, aes(pt, word)) + geom_col(fill = BLUE, width = 0.7) +
      geom_text(aes(label = sprintf("%.0f%%  (seen %d×)", 100 * pt, count)), hjust = -0.08, size = 4.3) +
      scale_x_continuous(labels = function(x) paste0(100 * x, "%"), limits = c(0, 1.25), breaks = seq(0, 1, 0.25)) +
      labs(title = sprintf("Probability of each word after \"%s\"  (T = %.1f)", last, input$temp),
           x = "Probability", y = NULL)
  })

  # ------------------------------------------------------------ Map of AI
  mp <- player("map_none", "map_play", 19, 160, start = 4, restart = TRUE)
  map_stage <- reactiveVal(1)
  observe(map_stage(mp$frame() %/% 5 + 1))
  # Selecting a circle (by hand or by the guided tour) plays the arrival of that circle, with its wave.
  observeEvent(input$map_pick, { k <- as.integer(input$map_pick); mp$run(k * 5 - 5, k * 5 - 1) })
  observeEvent(mp$playing(), if (!mp$playing()) mp$frame(map_stage() * 5 - 1), ignoreInit = TRUE)

  output$map_rings <- renderPlot({
    f <- mp$frame(); st <- f %/% 5 + 1; sub <- f %% 5
    grow <- c(0.35, 0.6, 0.8, 0.93, 1)[sub + 1]
    rr <- c(4, 3, 2, 1.05); cy <- -(4 - rr)                       # all circles touch at the bottom
    cols <- c("#dbe7f5", "#b3cdee", "#7fabe3", "#2a78d6")
    labs <- c("ARTIFICIAL INTELLIGENCE", "MACHINE LEARNING", "DEEP LEARNING", "GENERATIVE AI\n(LLMs)")
    ly <- c(3.05, 1.05, -0.9, -2.95); th <- seq(0, 2 * pi, length.out = 160)
    circ <- function(i, r) data.frame(x = r * cos(th), y = cy[i] + r * sin(th))
    g <- ggplot() + coord_equal(xlim = c(-4.4, 4.4), ylim = c(-4.2, 4.4)) + theme_void()
    for (i in seq_len(st)) {
      r <- if (i == st) rr[i] * grow else rr[i]
      g <- g + geom_polygon(data = circ(i, r), aes(x, y), fill = cols[i], colour = "white", linewidth = 1.2)
    }
    if (sub < 4) {                                                # the wave: two rings spreading outwards
      g <- g + geom_path(data = circ(st, rr[st] * grow * 1.07), aes(x, y), colour = ORANGE, linewidth = 1.3, alpha = 0.7) +
               geom_path(data = circ(st, rr[st] * grow * 1.16), aes(x, y), colour = ORANGE, linewidth = 0.9, alpha = 0.35)
    } else g <- g + geom_path(data = circ(st, rr[st]), aes(x, y), colour = ORANGE, linewidth = 1.8)
    show <- seq_len(if (sub >= 2) st else st - 1)
    if (length(show))
      g <- g + annotate("text", x = 0, y = ly[show], label = labs[show], fontface = "bold", size = 4.4, lineheight = 0.9,
                        colour = ifelse(show == 4, "white", "#1f3350"))
    g
  })
  output$map_text <- renderUI({
    m <- map_info[[map_stage()]]
    div(style = sprintf("border-left:6px solid %s;background:#f6f8fb;border-radius:10px;padding:14px 16px;margin-bottom:14px;", ORANGE),
        h4(sprintf("%d of 4 · %s", map_stage(), m$t)), p(m$d), p(HTML(m$w)), p(HTML(m$y), style = "margin-bottom:0"))
  })
  output$map_examples <- renderUI({
    ex <- map_sectors[[req(input$map_sector)]]; s <- map_stage(); cols <- c("#8fa9c9", "#5f97de", "#2f73c9", "#174a8f")
    card(lapply(1:4, function(i)
           div(style = sprintf("padding:6px 10px;margin-bottom:5px;border-left:5px solid %s;border-radius:4px;%s", cols[i],
                               if (i == s) "background:#fff3c4;" else "background:white;"),
               tags$b(paste0(map_levels[i], ". ")), ex[i])),
         p(style = "margin:8px 0 0 0;font-size:0.92em;color:#4b5563",
           "The four rows are all AI. The first row is AI that does not learn: people wrote its rules. The yellow row is the circle selected on the left. A real product often combines several rows."))
  })
  output$map_demo <- renderUI({
    s <- map_stage()
    if (s == 1) tagList(
      tags$b("Try it: you are the programmer. Write the rule of a spam filter by hand."),
      fluidRow(column(6, sliderInput("rule_links", "Flag as spam when links >", 0, 10, 8, step = 0.5, width = "100%")),
               column(6, sliderInput("rule_caps", "or when capitals (%) >", 0, 30, 26, step = 1, width = "100%"))),
      plotOutput("map_plot", height = 330),
      p("With two measurements, a person can find a good rule by trial and error. A real spam filter uses thousands of measurements, and nobody can tune thousands of thresholds by hand. This is the reason machine learning replaced hand-written rules."))
    else if (s == 2) tagList(tags$b("The same spam filter, learned: nobody typed a threshold."), plotOutput("map_plot", height = 330))
    else if (s == 3) tagList(tags$b("A boundary that no short rule describes, learned by a neural network."), plotOutput("map_plot", height = 330))
    else tagList(tags$b("A generative model produces new content. Here: new sentences."), br(),
                 actionButton("map_gen", "Write three new sentences", class = "btn-primary btn-sm"), uiOutput("map_sentences"))
  })
  output$map_plot <- renderPlot({
    s <- map_stage(); req(s < 4)
    base <- ggplot(spam, aes(links, caps)) + coord_cartesian(xlim = c(0, 10), ylim = c(0, 30), expand = FALSE) +
      scale_colour_manual(values = c(`0` = BLUE, `1` = ORANGE), labels = c("Normal", "Spam"), name = NULL) +
      labs(x = "Number of links", y = "Words in capitals (%)")
    if (s == 1) {
      a <- req(input$rule_links); b <- req(input$rule_caps); pred <- spam$links > a | spam$caps > b
      base + annotate("rect", xmin = a, xmax = 10, ymin = 0, ymax = 30, fill = ORANGE, alpha = 0.18) +
        annotate("rect", xmin = 0, xmax = a, ymin = b, ymax = 30, fill = ORANGE, alpha = 0.18) +
        geom_point(aes(colour = factor(y)), size = 2.6) +
        labs(title = sprintf("Your hand-written rule: %.0f%% of emails classified correctly", 100 * mean(pred == (spam$y == 1))),
             subtitle = "Orange area = flagged as spam by your rule")
    } else if (s == 2) {
      g <- spam_grid; g$p <- sigmoid(spam_fit[1] + spam_fit[2] * g$links + spam_fit[3] * g$caps)
      pr <- sigmoid(spam_fit[1] + spam_fit[2] * spam$links + spam_fit[3] * spam$caps)
      base + geom_raster(data = g, aes(fill = p), alpha = 0.5, interpolate = TRUE) +
        scale_fill_gradient2(low = BLUE, mid = "white", high = ORANGE, midpoint = 0.5, guide = "none") +
        geom_abline(slope = -spam_fit[2] / spam_fit[3], intercept = -spam_fit[1] / spam_fit[3], linetype = 2, linewidth = 1) +
        geom_point(aes(colour = factor(y)), size = 2.6) +
        labs(title = sprintf("Learned from 90 labelled emails: %.0f%% classified correctly", 100 * mean((pr > 0.5) == (spam$y == 1))),
             subtitle = "The machine found the three numbers that place the dashed line (Lesson 4)")
    } else {
      p <- map_nn$snaps[[length(map_nn$snaps)]]; g <- nn_grid; g$p <- nn_forward(p, as.matrix(g))$p; d <- map_nn$d
      acc <- mean((nn_forward(p, as.matrix(d[, 1:2]))$p > 0.5) == (d$y == 1))
      ggplot(g, aes(x1, x2)) + geom_raster(aes(fill = p), alpha = 0.6, interpolate = TRUE, show.legend = FALSE) +
        scale_fill_gradient2(low = ORANGE, mid = "white", high = BLUE, midpoint = 0.5, limits = c(0, 1)) +
        geom_contour(aes(z = p), breaks = 0.5, colour = "black", linewidth = 0.9) +
        geom_point(data = d, aes(colour = factor(y)), size = 1.9, show.legend = FALSE) +
        scale_colour_manual(values = c(`0` = ORANGE, `1` = BLUE)) +
        coord_cartesian(xlim = c(-1.5, 1.5), ylim = c(-1.5, 1.5), expand = FALSE) +
        labs(title = sprintf("Machine monitoring: healthy (blue) or faulty (orange), %.0f%% correct", 100 * acc),
             subtitle = "This network has one hidden layer of 6 neurons (Lesson 5). Deep networks stack many layers.",
             x = "Temperature (rescaled)", y = "Vibration (rescaled)")
    }
  })
  output$map_sentences <- renderUI({
    input$map_gen
    one <- function() {
      s <- "the"
      while (tail(s, 1) != "." && length(s) < 14) { np <- next_probs(tail(s, 1), 1); s <- c(s, sample(np$word, 1, prob = np$pt)) }
      txt <- gsub(" \\.", ".", paste(s, collapse = " ")); paste0(toupper(substr(txt, 1, 1)), substring(txt, 2))
    }
    card(tags$ul(style = "font-family:Georgia,serif;font-size:1.2em;", lapply(replicate(3, one()), tags$li)),
         p(style = "margin-bottom:0", "These sentences come from the word-counting model of Lesson 7, the simplest generative model: it read 26 sentences and writes new ones. Today's generative AI replaces the table of counts by a deep neural network trained on billions of words. The principle, predicting what comes next, is the same."))
  })

  # ---------------------------------------------------------------- Lesson 8
  ag_trace <- reactive(agent_trace(pick_in(input$ag_item, c("kettle", "toaster", "lamp")), as.integer(round(num_in(input$ag_qty, 1, 10, 3)))))
  ag <- player("ag_step", "ag_play", function() length(ag_trace()) - 1, 1300)
  observeEvent(ag_trace(), { ag$reset(); updateSliderInput(session, "ag_step", max = length(ag_trace()) - 1) })
  output$ag_diagram <- renderPlot({
    tr <- ag_trace(); k <- min(ag$frame(), length(tr) - 1) + 1; ev <- tr[[k]]
    n_mem <- sum(sapply(tr[seq_len(k)], function(e) e$kind == "observe"))
    tl <- c("check_stock", "get_price", "calculator")
    mark <- ifelse(ev$kind %in% c("act", "observe") & tl == (if (is.null(ev$tool)) "" else ev$tool), "> ", "   ")
    nodes <- data.frame(
      id = c("goal", "brain", "tools", "memory", "answer"), x = c(0, 1.6, 3.3, 2.45, 0), y = c(1, 1, 1, 0, 0),
      label = c("GOAL", "BRAIN\n(language model)", paste0("TOOLS\n", paste0(mark, tl, collapse = "\n")),
                sprintf("MEMORY\n%d observation%s", n_mem, ifelse(n_mem == 1, "", "s")), "ANSWER"))
    nodes$active <- nodes$id == c(goal = "goal", think = "brain", act = "tools", observe = "memory", answer = "answer")[[ev$kind]]
    edges <- data.frame(from = c("goal", "brain", "tools", "memory", "brain"), to = c("brain", "tools", "memory", "brain", "answer"),
                        lab = c("start", "1 · action", "2 · observation", "3 · memory", ""),
                        active = c(ev$kind == "think" && ev$step == 1, ev$kind == "act", ev$kind == "observe",
                                   ev$kind == "think" && ev$step > 1, ev$kind == "answer"))
    tag <- function(x, y, txt) annotate("text", x = x, y = y, label = txt, size = 3.5, colour = "#128f76", fontface = "bold", lineheight = 0.95)
    world <- function(x, y) annotate("label", x = x, y = y, label = "THE WORLD\nstock\nprices\ndelivery", size = 4.3, fontface = "bold", lineheight = 0.95,
                                     fill = "#fff8e6", colour = "#8a6d1b", label.padding = unit(0.6, "lines"), label.r = unit(0.45, "lines"))
    # the world is a node used only to place its arrow: its yellow box is drawn by world()
    nodes$draw <- TRUE; nodes <- rbind(nodes, data.frame(id = "world", x = 4.78, y = 1, label = "THE WORLD\nstock\nprices\ndelivery", active = FALSE, draw = FALSE))
    edges <- rbind(edges, data.frame(from = "world", to = "tools", lab = "facts", active = FALSE))
    facts <- function(x, y) annotate("text", x = x, y = y, label = "facts", size = 3.6, colour = "#6b7280", fontface = "italic")
    finish <- annotate("text", x = 0.22, y = 0.56, label = "finish", size = 3.6, fontface = "italic",
                       colour = if (ev$kind == "answer") ORANGE else "#6b7280")
    w <- session$clientData$output_ag_diagram_width
    # The world sits outside the agent: only the tools can read it. The green labels say where each part is in the live code.
    if (isTRUE(w < 560)) {                     # phone: two columns, the world above the tools
      nodes$x <- c(0.15, 1.5, 2.75, 1.5, 0.2, 2.75); nodes$y <- c(3, 3, 1.7, 0.45, 1.7, 3.05)
      on <- edges$active; edges$lab <- NULL
      lab <- function(x, y, txt, a) annotate("text", x = x, y = y, label = txt, size = 3.6, fontface = "italic", colour = if (a) ORANGE else "#6b7280")
      flow_plot(nodes, edges, xlim = c(-0.35, 3.3), ylim = c(-0.25, 3.7), px = c(w, 440)) +
        facts(3.07, 2.4) + world(2.75, 3.05) +
        lab(0.69, 3.17, "start", on[1]) + lab(1.92, 2.17, "1 · action", on[2]) + lab(2.68, 0.93, "2 · observation", on[3]) +
        lab(1.05, 1.75, "3 · memory", on[4]) + lab(0.42, 2.3, "finish", on[5]) +
        tag(0.15, 2.68, "code:\nsection 5") + tag(1.5, 3.4, "code: section 3") + tag(2.75, 3.6, "code: section 1") + tag(2.75, 1.2, "code: section 2") +
        tag(1.5, 0.02, "the loop (1, 2, 3 and again)\ncode: section 4") + tag(0.2, 1.4, "code:\nsection 4")
    }
    else
      flow_plot(nodes, edges, xlim = c(-0.5, 5.35), ylim = c(-0.45, 1.72), px = c(w, 330)) + world(4.78, 1) +
        tag(0, 1.24, "code: section 5") + tag(1.6, 1.33, "code: section 3") + tag(3.3, 1.56, "code: section 2") +
        tag(4.78, 1.56, "code: section 1") + tag(2.45, -0.33, "code: section 4") + tag(0, -0.24, "code: section 4") +
        tag(2.45, 0.66, "THE LOOP\n1, 2, 3 and again\ncode: section 4") + finish
  }, height = function() if (isTRUE(session$clientData$output_ag_diagram_width < 560)) 440 else 330)
  output$ag_log <- renderUI({
    tr <- ag_trace(); k <- min(ag$frame(), length(tr) - 1) + 1
    line <- function(e, cur) {
      head <- switch(e$kind, goal = "Goal", think = sprintf("Step %d · Thought", e$step), act = "Action (the brain names a tool)",
                     observe = "Observation (the tool replies; saved in memory)", answer = "Answer")
      colr <- switch(e$kind, goal = "#33415c", think = BLUE, act = ORANGE, observe = "#1a9850", answer = "#33415c")
      div(style = sprintf("padding:3px 8px;border-left:4px solid %s;margin-bottom:4px;%s", colr, if (cur) "background:#fff3c4;" else ""),
          tags$b(style = paste0("color:", colr), paste0(head, ": ")),
          if (e$kind %in% c("act", "observe")) tags$code(e$text) else e$text)
    }
    card(tags$b("What happens, event by event"), br(), lapply(seq_len(k), function(i) line(tr[[i]], i == k)))
  })
  # The code panel. With FREE_CODE_EDITORS the text typed by the reader is run. Otherwise the reader's choice
  # only selects one of the fixed exercises: the code that runs is built on the server from fixed texts.
  editor_result <- function(code) if (is.null(code) || !nzchar(trimws(code))) "(The editor is empty. Press \"Restore the original code\" to start again.)" else run_code(code)
  fixed_panel <- function(prefix, code, exercises) {
    chosen <- reactive(exercises[[pick_in(input[[paste0(prefix, "_ex")]], names(exercises))]])
    result <- reactive(apply_edits(code, chosen()$edits))
    output[[paste0(prefix, "_view")]] <- renderUI(code_view(result(), paste0(prefix, "_pre")))
    output[[paste0(prefix, "_out")]]  <- renderText(run_code(result()$code))
    output[[paste0(prefix, "_note")]] <- renderUI(div(style = "background:#fff8e6;border-left:4px solid #f0b429;border-radius:6px;padding:10px 14px;margin-bottom:14px;",
                                                      tags$b("What changed, and what to look for"), p(style = "margin:6px 0 0 0", chosen()$note)))
  }
  if (FREE_CODE_EDITORS) {
    ag_code <- debounce(reactive(input$ag_code), 1000)
    output$ag_out <- renderText(editor_result(ag_code()))
    observeEvent(input$ag_reset, updateTextAreaInput(session, "ag_code", value = AGENT_CODE))
  } else fixed_panel("ag", AGENT_CODE, AGENT_EXERCISES)

  # ---------------------------------------------------------------- Lesson 9
  rg <- player("rag_stage", "rag_play", 6, 1800, min = 1, start = 6)
  observeEvent(input$rag_example, updateTextInput(session, "rag_q", value = input$rag_example), ignoreInit = TRUE)
  rag_q <- debounce(reactive(input$rag_q), 600)
  rag <- reactive({
    q <- rag_q(); validate(need(is.character(q) && length(q) == 1 && nzchar(trimws(q)), "Type a question on the left.")); q <- substr(q, 1, 300); e <- rag_env; w <- e$words_of(q)
    scores <- sapply(e$doc_vectors, e$cosine, b = e$to_vector(w)); found <- e$retrieve(q, k = as.integer(round(num_in(input$rag_k, 1, 3, 2))))
    list(q = q, words = w, known = w[w %in% e$vocabulary], scores = as.numeric(scores), found = found,
         prompt = if (length(found)) e$build_prompt(q, found), answer = e$generate(q, found))
  })
  output$rag_diagram <- renderPlot({
    s <- rg$frame()
    nodes <- data.frame(id = c("q", "v", "c", "docs", "top", "p", "a"), x = c(0, 1.55, 3.1, 4.55, 3.1, 1.55, 0), y = c(1, 1, 1, 1, 0, 0, 0),
                        label = c("1  QUESTION", "2  WORDS TO\nVECTOR", "3  COMPARE with\nevery passage",
                                  sprintf("DOCUMENTS\n%d passages,\nvectors ready", length(rag_env$documents)),
                                  "4  KEEP THE\nTOP k", "5  BUILD THE\nPROMPT", "6  MODEL\nANSWERS"))
    nodes$active <- nodes$id == c("q", "v", "c", "top", "p", "a")[s] | (s == 3 & nodes$id == "docs")
    edges <- data.frame(from = c("q", "v", "docs", "c", "top", "q", "p"), to = c("v", "c", "c", "top", "p", "p", "a"),
                        active = c(s == 2, s == 3, s == 3, s == 4, s == 5, s == 5, s == 6))
    # the green labels say where each stage is in the live code below
    wpx <- session$clientData$output_rag_diagram_width; narrow <- isTRUE(wpx < 560)
    sec <- function(x, y, n) annotate("text", x = x, y = y, size = 3.5, colour = "#128f76", fontface = "bold",
                                      label = if (narrow) paste("code:", n) else paste0("code: section", if (grepl("and", n)) "s " else " ", n))
    if (narrow) {                              # phone: two columns instead of one row of four boxes
      nodes$x <- c(0.55, 2.25, 2.25, 0.7, 2.25, 0.55, 0.55); nodes$y <- c(3, 3, 2, 2, 1, 1, 0)
      qp <- edges$active[6]; edges <- edges[-6, ]              # question -> prompt is drawn by hand, to the left of DOCUMENTS
      ux <- wpx / (3.55 * 1.1); uy <- 440 / (4 * 1.1); hb <- function(i) label_half_px(nodes$label[i], 4)
      ax <- 0.7 - (hb(4)[1] + 12) / ux                           # just to the left of the DOCUMENTS box
      flow_plot(nodes, edges, xlim = c(-0.3, 3.25), ylim = c(-0.4, 3.6), size = 4, px = c(wpx, 440)) +
        annotate("segment", x = ax, xend = ax, y = 3 - (hb(1)[2] + 5) / uy, yend = 1 + (hb(6)[2] + 7) / uy, colour = if (qp) ORANGE else "#9aa5b8", linewidth = if (qp) 1.8 else 0.8,
                 arrow = arrow(length = unit(0.13, "inches"), type = "closed")) +
        sec(0.55, 3.32, "7") + sec(2.25, 3.36, "2 and 3") + sec(2.82, 1.5, "4") + sec(0.78, 1.55, "1") + sec(1.42, 0.72, "5") + sec(1.42, 0, "6")
    } else
      flow_plot(nodes, edges, xlim = c(-0.6, 5.2), ylim = c(-0.5, 1.6), size = 4, px = c(wpx, 300)) +
        sec(0, 1.26, "7") + sec(1.55, 1.36, "2 and 3") + sec(3.1, 1.36, "4") + sec(4.55, 1.47, "1") +
        sec(3.1, -0.36, "4") + sec(1.55, -0.36, "5") + sec(0, -0.36, "6")
  }, height = function() if (isTRUE(session$clientData$output_rag_diagram_width < 560)) 440 else 300)
  output$rag_msg <- renderUI({
    r <- rag(); s <- rg$frame(); e <- rag_env; top <- which.max(r$scores)
    fmt <- function(i) paste(sprintf("[%d] %.2f", i, r$scores[i]), collapse = ", ")
    txt <- switch(s,
      sprintf("<b>Stage 1. The question.</b> \"%s\"", htmltools::htmlEscape(r$q)),
      sprintf("<b>Stage 2. Words, then a vector.</b> Common words are removed. Words kept: <b>%s</b>. Words found in the documents' vocabulary: <b>%s</b>. The question becomes a vector of %d numbers, one per vocabulary word.",
              htmltools::htmlEscape(if (length(r$words)) paste(r$words, collapse = ", ") else "none"),
              if (length(r$known)) paste(r$known, collapse = ", ") else "none", length(e$vocabulary)),
      if (max(r$scores) > 0) sprintf("<b>Stage 3. Compare.</b> The cosine similarity between the question and each of the %d passages is computed. Highest score: passage %d, with %.2f.", length(r$scores), top, r$scores[top])
      else "<b>Stage 3. Compare.</b> The question shares no word with any passage: every score is 0.",
      if (length(r$found)) sprintf("<b>Stage 4. Keep the top k.</b> Retrieved: %s. The other passages are discarded.", fmt(r$found))
      else "<b>Stage 4. Keep the top k.</b> No passage reaches the minimum score of 0.10. Nothing is retrieved.",
      if (length(r$found)) "<b>Stage 5. Build the prompt.</b> An instruction, the retrieved passages and the question are joined into one text. This text is what the model receives."
      else "<b>Stage 5. Build the prompt.</b> There is no passage to paste. A careful system stops here and does not ask the model.",
      if (length(r$found)) "<b>Stage 6. The answer.</b> The model writes its answer from the passages in the prompt and names its source."
      else "<b>Stage 6. The answer.</b> No passage was retrieved, so the model is not asked. The system replies that it cannot answer. This is better than an invented answer.")
    card(HTML(txt))
  })
  output$rag_bars <- renderPlot({
    r <- rag(); s <- rg$frame(); req(s >= 3); e <- rag_env
    d <- data.frame(id = seq_along(r$scores), score = r$scores, title = sub(":.*", "", e$documents))
    d$lab <- factor(sprintf("[%d] %s", d$id, d$title), levels = rev(sprintf("[%d] %s", d$id, d$title)))
    d$kept <- s >= 4 & d$id %in% r$found
    ggplot(d, aes(score, lab, fill = kept)) + geom_col(width = 0.7, show.legend = FALSE) +
      geom_text(aes(label = sprintf("%.2f", score)), hjust = -0.15, size = 4.2) +
      scale_fill_manual(values = c(`FALSE` = "#b8c4d6", `TRUE` = ORANGE)) +
      scale_x_continuous(limits = c(0, 1.08), breaks = seq(0, 1, 0.25)) +
      labs(title = if (s >= 4) "Similarity of each passage to the question (orange = retrieved)" else "Similarity of each passage to the question",
           x = "Cosine similarity", y = NULL)
  })
  output$rag_prompt <- renderUI({
    r <- rag(); s <- rg$frame(); req(s >= 5)
    tagList(
      card(tags$b("The prompt sent to the model"),
           if (length(r$found)) tags$pre(style = "white-space:pre-wrap;margin:6px 0 0 0;", r$prompt)
           else p(style = "margin:6px 0 0 0", "No prompt: nothing was retrieved.")),
      if (s >= 6) div(style = "background:#e8f5ec;border-left:5px solid #1a9850;border-radius:8px;padding:12px 16px;margin-bottom:14px;",
                      tags$b("Answer: "), r$answer))
  })
  if (FREE_CODE_EDITORS) {
    rag_code <- debounce(reactive(input$rag_code), 1000)
    output$rag_out <- renderText(editor_result(rag_code()))
    observeEvent(input$rag_reset, updateTextAreaInput(session, "rag_code", value = RAG_CODE))
  } else fixed_panel("rag", RAG_CODE, RAG_EXERCISES)

  # --------------------------------------------------------------- Lesson 10
  lapply(seq_along(myths), function(i) {
    output[[paste0("qa", i)]] <- renderUI({
      ans <- input[[paste0("q", i)]]; req(ans); ok <- ans == myths[[i]]$a
      div(style = sprintf("border-left:4px solid %s;padding-left:10px;", ifelse(ok, "#1a9850", "#d73027")),
          tags$b(sprintf("%s It is a %s.", ifelse(ok, "Correct.", "Not this time."), tolower(myths[[i]]$a))), " ", myths[[i]]$w)
    })
  })
  output$quiz_score <- renderUI({
    ans <- lapply(seq_along(myths), function(i) input[[paste0("q", i)]])
    done <- sum(!sapply(ans, is.null)); req(done > 0)
    right <- sum(mapply(function(a, m) !is.null(a) && a == m$a, ans, myths))
    card(tags$b(sprintf("Score: %d correct out of %d answered (%d statements).", right, done, length(myths))))
  })
}

shinyApp(ui, server)
