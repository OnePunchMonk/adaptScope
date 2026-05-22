from adaptscope.data import ImageCsvDataset, make_few_shot_split


def test_image_csv_dataset_loads_relative_paths(tiny_image_dataset):
    dataset = ImageCsvDataset(tiny_image_dataset, "labels.csv")

    assert len(dataset) == 8
    assert dataset.classes == ["green", "red"]
    assert dataset[0]["image"].mode == "RGB"


def test_few_shot_split_is_deterministic(tiny_image_dataset):
    dataset = ImageCsvDataset(tiny_image_dataset, "labels.csv")

    split_a = make_few_shot_split(dataset.labels, k_per_class=2, seed=7)
    split_b = make_few_shot_split(dataset.labels, k_per_class=2, seed=7)

    assert split_a == split_b
    assert len(split_a.train) == 4
    assert len(split_a.val) == 2
