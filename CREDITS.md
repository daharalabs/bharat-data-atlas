# Credits

## Origins

Bharat Data Atlas began as a design brief in the ERA V5 course by The School of AI (Session 3, 2026). The course is the
project's primary reference and is cited where its ideas are used. Its lesson text, transcript and widgets belong to the
instructor and are not redistributed here. We are grateful for the questions it asked and left open.

## People and prior work

- **D6 proxy code** by Sourav Dhar, co-work with Kunal Sinha and Vijay Patil. This project's proxy models build on it.
- **Tokenizer harness** from the course lab's Team 3 (Soham Niyogi, Riya Agrahari and others). Cited and
  re-implemented, not copied.
- **Decontamination rule** (13-word and 20-token code n-grams) from the course lab's Team 9 (Nisarg Tike, Raghav Tayal,
  Anusha Umashankar and others; `teams/09-evaluation/decontam`). Cited and re-implemented, not copied.
- **Near-duplicate rule** (word 5-gram shingles, Jaccard 0.8) from the course lab's Team 1 (Kunal Sinha, Aneesha Das and
  others; `teams/01-data-a/dedup`). Cited and re-implemented, not copied.
- **[BrahmicTokenizer-131K](https://huggingface.co/theschoolofai/BrahmicTokenizer-131K)** (Apache-2.0), used as a
  reference tokenizer.
- **[FLORES-200](https://github.com/facebookresearch/flores)** (NLLB Team, CC-BY-SA-4.0), the parallel evaluation
  sentences behind the fertility and parity numbers. The text is downloaded by the code and not redistributed here.

Thank you to everyone whose work this builds on. If a credit is missing or wrong, please open an issue.
