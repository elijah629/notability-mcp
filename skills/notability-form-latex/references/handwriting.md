# Train and evaluate handwriting

1. Extract every local source using repeated `--source`. Include an optional existing `--labeled` corpus with its original train, validation and test assignments. Use fresh output directories for each extraction and review run.

   ```sh
   mkdir -p .private/output/notability-restart .private/models .private/reviews
   nix run . -- prepare --source data --source /mnt/nas/Backups/Notability \
     --labeled .private/data/personal/corpus.jsonl \
     --out .private/output/notability-restart/corpus-v3
   nix run . -- review --corpus .private/output/notability-restart/corpus-v3 \
     --out .private/output/notability-restart/review-v3
   ```

2. Open the review directory's `index.html`. Each cell shows native ink and ordered stroke IDs. Compare it with a full-page `view` of the source. Each reviewer writes one JSON line per reviewed cell in a separate local file. Supply the actual transcription, select the exact strokes in native order, and confirm authorship only where known. Example format:

   ```json
   {"id":"sourcehash-12","reviewer":"reviewer-a","label":"x","stroke_ids":["38:76","38:77"],"personal_authorship":true}
   ```

   Two distinct reviewers must agree. Disagreements, blank cells and ambiguous writing stay outside the glyph library. Cell prompts can be wrong. Larger samples contribute to style training through their vector geometry. For new glyphs, collect isolated writing samples and review their exact source strokes.

3. Select a fresh private model directory. Run this CPU training command yourself after review.

   ```sh
   nix run . -- train --corpus .private/output/notability-restart/corpus-v3 \
     --candidates .private/output/notability-restart/review-v3/candidates.jsonl \
     --review .private/reviews/reviewer-a.jsonl --review .private/reviews/reviewer-b.jsonl \
     --out .private/models/m028
   ```

   Training fits a small CPU network to native cubic geometry. It uses the raw pen pool and eligible supplied training geometry, deduplicates shared stroke UUIDs, and excludes native archives linked to the supplied holdout by source hash or stroke UUID. Reviewed glyphs preserve recognizable forms. Generation chooses an example and applies bounded learned cubic variations and small seeded baseline, spacing and slant variations. It composes individual glyphs, so joins and flowing cursive need visual evaluation.

4. Read `training.json` for source usage, coverage and held-out geometric error. Generate different seeds for an unseen sentence, repeated letters, and a nested fraction and matrix using `notability draw`. Compare actual handwriting side by side. Keep a fixed seed for review. A geometric score alone cannot establish legibility or style fidelity.

   ```sh
   nix run . -- draw --model .private/models/m028 --seed 419 \
     --latex '\frac{x^2+1}{\sqrt{y}}' --out .private/output/math-proof.svg
   ```
