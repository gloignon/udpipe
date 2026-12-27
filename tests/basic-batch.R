library(udpipefast)

model <- udpipe_load_model(system.file("dummydata", "toymodel.udpipe", package = "udpipefast"))
texts <- c("Ik ben de weg kwijt. Waar ben ik?", "", "Café.", "Ik ben de weg kwijt.")
ids <- c("a", "b", "é", "a")
for (mode in c("default", "none")) {
  annotate <- function(x, id) {
    udpipe_annotate(model, x, id, tagger = mode, parser = mode, basic = TRUE)
  }
  individual <- Map(annotate, texts, ids)
  expected <- do.call(rbind, individual)
  rownames(expected) <- NULL
  stopifnot(identical(annotate(texts, ids), expected))
}

# Cross a batch boundary with mixed sentence lengths and empty documents.
corpus <- rep(texts, 300)
doc_ids <- rep(ids, 300)
cpu <- udpipe_annotate(model, corpus, doc_ids, basic = TRUE)
gpu <- udpipe_annotate(model, corpus, doc_ids, basic = TRUE, metal = TRUE)
stopifnot(identical(cpu, gpu))

documents <- data.frame(doc_id = ids, text = texts)
for (input in list(documents, setNames(texts, ids))) {
  serial <- udpipe(input, model, basic = TRUE)
  workers <- udpipe(input, model$file, basic = TRUE, parallel.cores = 2L, parallel.chunksize = 1L)
  stopifnot(identical(serial, workers))
}
