# Acknowledgments and AI assistance

**AI assistance.**
- This project was carried out with substantial help from an AI coding agent working under
  the author's direction. The agent wrote most of the code, ran the experiments, searched
  for prior art and drafted the documents.
- The author chose the research direction, set the rules of evidence below, and is
  responsible for the content.

**Rules every result in this repository follows:**
- Every number comes from a committed script, and its raw output is in the repository.
- Protocols were committed before their confirmatory runs, and deviations are logged in
  each protocol.
- Exploratory results are labelled as such.
- Negative results are kept.

**Third-party code.**
- The framework code under test (verl, slime, SkyRL, TRL, OpenRLHF, NeMo RL, prime-rl,
  transformers) is not vendored. It is read at the commits pinned in `frameworks.lock`.
- The patch in `correction/` applies to verl (Apache-2.0).
- polgrad 0.2.1 (Apache-2.0) is installed from PyPI and used as a baseline.
- GPT-2 weights (OpenAI, MIT licence) are used for E4.

**Prior work this project builds on or rediscovers** is listed in `NOVELTY.md`. In
particular:
- SkyRL #1278 for the step-wise GSPO observation;
- verl #7580 and outcome–mass alignment for the linear weighting problem and its fix;
- verl #8984 for the move-the-cut test;
- a CodeRabbit review comment on verl #8754, which identified the defect in finding 008
  before we did.
