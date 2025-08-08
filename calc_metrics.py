from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import NamedTuple
import json
from tqdm import tqdm
import numpy as np
import numpy.typing as npt
from skimage.draw import polygon
from skimage import io


class MatchResult(NamedTuple):
    found: set
    lost: set
    ghost: set


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def draw_label_image(markup: dict) -> npt.NDArray:
    size = markup["size"][::-1]
    objects = markup["objects"]
    image = np.zeros(size, dtype=int)
    for i, obj in enumerate(objects):
        if obj["type"] == "region":
            for k, item in enumerate(obj["data"]):
                if k == 0:
                    fill = i + 1
                else:
                    fill = 0
                rc = np.stack(item)
                rr, cc = polygon(rc[:, 1], rc[:, 0], shape=image.shape)
                image[rr, cc] = fill
    return image


def jaccard_metric(mask1: npt.NDArray, mask2: npt.NDArray) -> float:
    return (
        np.bitwise_and(mask1, mask2).sum() / np.bitwise_or(mask1, mask2).sum()
    )


def match_objects(
    ref_labels: npt.NDArray, exp_labels: npt.NDArray, jaccard_coef: float = 0.5
) -> MatchResult:
    intersections = defaultdict(set)
    overlapping = np.where((ref_labels > 0) & (exp_labels > 0))

    for i, j in zip(*overlapping):
        ref_label = ref_labels[i, j]
        exp_label = exp_labels[i, j]
        intersections[ref_label].add(exp_label)

    found_exp = set()
    found_ref = set()
    for ref_label, exp_label_set in tqdm(intersections.items()):
        ref = ref_labels == ref_label
        jaccard_values: dict[int, float] = dict()
        for exp_label in exp_label_set:
            exp = exp_labels == exp_label
            # union = np.where((ref > 0) | (exp > 0))
            # i_min, i_max = min(union[0]), max(union[0])
            # j_min, j_max = min(union[1]), max(union[1])
            jaccard = jaccard_metric(ref, exp)
            if jaccard >= jaccard_coef:
                jaccard_values[exp_label] = jaccard
        if jaccard_values:
            if len(jaccard_values) > 1:
                print(ref_label)
                print(jaccard_values)
            found_exp.add(max(jaccard_values, key=jaccard_values.get))
            found_ref.add(ref_label)

    all_ref_labels = set(np.unique(ref_labels)) - {0}
    all_exp_lables = set(np.unique(exp_labels)) - {0}
    ghost = all_exp_lables - found_exp
    lost = all_ref_labels - found_ref
    return MatchResult(found_exp, lost, ghost)


def draw_mask(labeled_image: npt.NDArray, labels: set):
    image = np.zeros_like(labeled_image, dtype=bool)
    for label in labels:
        image += labeled_image == label
    return image


def save_mask_as_uint8(image: npt.NDArray, path: Path):
    io.imsave(path, np.uint8(image * 255))


def main(
    ref_markup_path: Path,
    exp_markup_path: Path,
    jaccard_thresh: float = 0.5,
    debug: bool = False,
):
    print("Load masks... ", end="")
    ref_gmc = read_json(ref_markup_path)
    exp_gmc = read_json(exp_markup_path)
    ref_labels = draw_label_image(ref_gmc)
    exp_labels = draw_label_image(exp_gmc)
    print("Done")
    match_result = match_objects(ref_labels, exp_labels, jaccard_thresh)
    dice_obj = (
        2
        * len(match_result.found)
        / (
            len(match_result.ghost)
            + len(match_result.lost)
            + 2 * len(match_result.found)
        )
        * 100
    )

    ref_mask = ref_labels != 0
    exp_mask = exp_labels != 0
    dice = (
        2
        * (np.bitwise_and(ref_mask, exp_mask).sum())
        / (ref_mask.sum() + exp_mask.sum())
        * 100
    )
    if debug:

        print("Save masks...", end="")
        save_mask_as_uint8(ref_mask, exp_markup_path.parent / "ref_markup.png")
        save_mask_as_uint8(exp_mask, exp_markup_path.parent / "exp_markup.png")

        found_mask = draw_mask(exp_labels, match_result.found)
        save_mask_as_uint8(
            found_mask,
            exp_markup_path.parent / "found.png",
        )

        lost_mask = draw_mask(ref_labels, match_result.lost)
        save_mask_as_uint8(lost_mask, exp_markup_path.parent / "lost.png")
        ghost_mask = draw_mask(exp_labels, match_result.ghost)
        save_mask_as_uint8(ghost_mask, exp_markup_path.parent / "ghost.png")
        print("Done")
    (
        exp_markup_path.parent / f"{exp_markup_path.stem}_report.json"
    ).write_text(
        json.dumps({"dice_obj": round(dice_obj, 2), "dice": round(dice, 2)})
    )


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("ref_markup_path", type=Path)
    parser.add_argument("exp_markup_path", type=Path)
    parser.add_argument("--jaccard-thresh", "-j", type=float, default=0.5)
    parser.add_argument("--debug", "-d", action="store_true")
    args = parser.parse_args()
    main(**vars(args))
