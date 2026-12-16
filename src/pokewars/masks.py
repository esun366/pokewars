import logging
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from pokewars.data import ARTIFACTS, EXT_DIR, MASK_WEIGHTS, MASKS, N_SPECIES
from pokewars.render import RENDER_SIZE

log = logging.getLogger(__name__)
ART, HOME, FEMALE, ART_FORM, HOME_FORM = range(5)
FORM_URLS = ARTIFACTS / "form_urls.tsv"


def square_image(image: Image.Image) -> Image.Image | None:
    box = image.getbbox()
    if box is None:
        return None
    image = image.crop(box)
    w, h = image.size
    side = max(w, h)
    square = Image.new(image.mode, (side, side))
    square.paste(image, ((side - w) // 2, (side - h) // 2))
    return square.resize((RENDER_SIZE, RENDER_SIZE), Image.LANCZOS)


def square_alpha(path: Path) -> np.ndarray | None:
    square = square_image(Image.open(path).convert("RGBA").split()[3])
    return None if square is None else np.array(square)


def download_forms(forms_dir: Path) -> None:
    for line in FORM_URLS.read_text().splitlines():
        name, url = line.split("\t")
        path = forms_dir / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            # a partial file at the final path would never be fetched again
            partial = path.with_name(path.name + ".part")
            urllib.request.urlretrieve(url, partial)
            Image.open(partial).verify()
            partial.replace(path)


def masks_command(
    forms_dir: Path = Path("forms"), out: Path = MASKS, weights_out: Path = MASK_WEIGHTS
) -> None:
    """Build every source mask and the per-mask render weights."""
    download_forms(forms_dir)
    rows = base_masks() + form_masks(forms_dir)
    mask, dex0, source, name = (np.array(column) for column in zip(*rows, strict=True))
    np.savez_compressed(out, mask=mask, dex0=dex0, source=source, name=name)
    per_species = np.bincount(dex0, minlength=N_SPECIES)
    weights = 1.0 / per_species[dex0]
    np.save(weights_out, (weights / weights.sum()).astype(np.float32))
    log.info(f"masks {len(mask)}, per source {np.bincount(source)}, most per species {per_species.max()}")


def base_masks() -> list[tuple]:
    rows = []
    for code, folder in ((ART, "art"), (HOME, "v_home")):
        for dex in range(1, N_SPECIES + 1):
            path = EXT_DIR / folder / f"{dex}.png"
            mask = square_alpha(path) if path.exists() and path.stat().st_size else None
            if mask is not None:
                rows.append((mask, dex - 1, code, str(dex)))
    return rows


def form_masks(forms_dir: Path) -> list[tuple]:
    pokemon = pd.read_csv(EXT_DIR / "pokemon.csv")
    species = dict(zip(pokemon.id, pokemon.species_id, strict=True))
    rows = []
    for code, folder in ((FEMALE, "female"), (ART_FORM, "art_f"), (HOME_FORM, "home_f")):
        for path in sorted((forms_dir / folder).iterdir()):
            pokemon_id = int(re.match(r"\d+", path.name).group())
            mask = square_alpha(path) if pokemon_id in species and path.stat().st_size else None
            if mask is None:
                log.info(f"skip {path}")
            else:
                rows.append((mask, species[pokemon_id] - 1, code, path.stem))
    return rows
