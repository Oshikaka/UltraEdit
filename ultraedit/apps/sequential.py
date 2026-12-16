"""Sequential edits on the FLUX image editor: every round edits the previous round's output, with the same seed.

A chain is a dict with
  image     path or PIL image of the first input;
  prompts   n + 1 descriptions: of the input, then of the image after each round (round k edits prompts[k - 1] ->
            prompts[k]; prompts that differ only where the round changes the image work best);
  subject   optional subject phrase (as for a single edit);
  seed      optional, default 0.
A chain whose prompts are all equal makes zero edits in a row: each round returns the VAE reconstruction of its input.
"""
from .. import image as E


def edit_chain(ed, chain, seed=None, return_sources=False):
    """Run the rounds of `chain` in order and yield each round's EditResult (with its prepared source
    (X_src, decoded source) as a pair (result, source) if return_sources). The output image of round k is the input of
    round k + 1."""
    seed = chain.get("seed", 0) if seed is None else seed
    image, prompts = chain["image"], chain["prompts"]
    for k in range(1, len(prompts)):
        src = E.prepare_source(ed, image)
        case = dict(name=f"{chain.get('name', 'chain')}_round{k}", source_prompt=prompts[k - 1],
                    target_prompt=prompts[k], subject=chain.get("subject"))
        res = E.edit(ed, case, seed=seed, src=src)
        yield (res, src) if return_sources else res
        image = res.image.copy()   # the next round edits this output even if the caller changes res.image
