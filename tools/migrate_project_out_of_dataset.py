"""Move the user's project out of the dataset folder.

The project was created with its folder inside the dataset, so ``project.json``
and ``models/`` ended up among the user's images. This moves the project
parts to a sibling directory and leaves the dataset with just the images.

Run: ``python tools/migrate_project_out_of_dataset.py``
"""

import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

DATASET = pathlib.Path("data/连接法兰模型")
#: Where the project should live — a sibling of the dataset.
PROJECT = pathlib.Path("data/连接法兰模型_项目")

#: Things that belong to the project, not to the dataset.
PROJECT_ENTRIES = ("project.json", "models", "results")


def main() -> None:
    if not DATASET.is_dir():
        print(f"dataset not found: {DATASET}")
        return

    # The project may be nested anywhere inside the dataset. Find it.
    found = []
    for entry in PROJECT_ENTRIES:
        found.extend(DATASET.rglob(entry))

    if not found:
        print("nothing to move — no project artifacts inside the dataset")
        return

    # The project root is the folder holding project.json. There can be
    # more than one (the user may have re-created the project by hand),
    # so every one of them is moved.
    roots = {p.parent for p in found if p.name == "project.json"}
    if not roots:
        print("no project.json found inside the dataset")
        return

    # Deepest first: a nested project is moved before its parent, so the
    # parent's copy does not clobber it.
    ordered = sorted(roots, key=lambda p: len(p.parts), reverse=True)
    for index, root in enumerate(ordered):
        target_root = PROJECT
        if index > 0:
            # A second project gets its own folder, named after where it
            # was found.
            target_root = PROJECT / f"nested_{root.name}"

        print(f"project root   : {root}")
        target_root.mkdir(parents=True, exist_ok=True)

        for entry in PROJECT_ENTRIES:
            source = root / entry
            if not source.exists():
                continue
            target = target_root / entry

            if not target.exists():
                shutil.move(str(source), str(target))
                print(f"  moved         : {source} -> {target}")
                continue

            # The target already exists. Merge the contents, keeping the
            # files that are already there — those are the ones the user
            # actually trained.
            if source.is_dir():
                for item in sorted(source.iterdir()):
                    dest = target / item.name
                    if dest.exists():
                        print(f"  skip (exists) : {dest}")
                        continue
                    shutil.move(str(item), str(dest))
                    print(f"  moved         : {item} -> {dest}")
                shutil.rmtree(source, ignore_errors=True)
            else:
                print(f"  skip (exists) : {target}")

        # The project root itself is removed once it is empty.
        if root != DATASET and root.is_dir() and not any(root.iterdir()):
            root.rmdir()
            print(f"  removed empty : {root}")

    # Tidy up the now-empty folders left behind.
    for directory in sorted(DATASET.rglob("*"), reverse=True):
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
            print(f"  removed empty : {directory}")

    print(f"\ndataset is now : {DATASET}")
    print(f"project is now : {PROJECT}")


if __name__ == "__main__":
    main()
