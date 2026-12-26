"""Unit tests for feature extraction API boundaries."""

import pytest

from st_name_ranking.learning.features import FeatureBatchContext, FeatureExtractor
from st_name_ranking.learning.model import BradleyTerryModel


def test_batch_extract_accepts_cache_metadata_only_through_context():
    extractor = FeatureExtractor()

    with pytest.raises(TypeError):
        extractor.batch_extract(["Anna"], name_ids=[1])


def test_batch_extract_validates_context_name_id_length():
    extractor = FeatureExtractor()

    with pytest.raises(ValueError, match="name_ids"):
        extractor.batch_extract(["Anna", "Peter"], context=FeatureBatchContext(name_ids=[1]))


def test_votes_against_a_long_name_outweigh_one_vote_for_it():
    extractor = FeatureExtractor()
    long_name, short_name = extractor.batch_extract(["Christoffer", "Bo"])
    model = BradleyTerryModel(extractor.get_feature_names())

    model.update(long_name, short_name, -1)
    for _ in range(5):
        model.update(short_name, long_name, -1)

    assert model.get_utility(short_name) > model.get_utility(long_name)
