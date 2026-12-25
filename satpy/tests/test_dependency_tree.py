"""Unit tests for the dependency tree class and dependencies."""

import os

import pytest

from satpy.dependency_tree import DependencyTree
from satpy.tests.utils import make_cid, make_dataid


class TestDependencyTree:
    """Test the dependency tree.

    This is what we are working with::

        None (No Data)
         +DataID(name='comp19')
         + +DataID(name='ds5', resolution=250, modifiers=('res_change',))
         + + +DataID(name='ds5', resolution=250, modifiers=())
         + + +__EMPTY_LEAF_SENTINEL__ (No Data)
         + +DataID(name='comp13')
         + + +DataID(name='ds5', resolution=250, modifiers=('res_change',))
         + + + +DataID(name='ds5', resolution=250, modifiers=())
         + + + +__EMPTY_LEAF_SENTINEL__ (No Data)
         + +DataID(name='ds2', resolution=250, calibration=<calibration.reflectance>, modifiers=())

    """

    @pytest.fixture
    def dependency_tree(self):
        """Create the test tree."""
        dependency_tree = DependencyTree(None, None, None)

        composite_1 = make_cid(name="comp19")
        dependency_1 = make_dataid(name="ds5", resolution=250, modifiers=("res_change",))
        dependency_1_1 = make_dataid(name="ds5", resolution=250, modifiers=tuple())
        node_composite_1 = dependency_tree.add_leaf(composite_1)
        node_dependency_1 = dependency_tree.add_leaf(dependency_1, node_composite_1)
        dependency_tree.add_leaf(dependency_1_1, node_dependency_1)
        # ToDo: do we really want then empty node to be at the same level as the unmodified data?
        node_dependency_1.add_child(dependency_tree.empty_node)

        dependency_2 = make_cid(name="comp13")
        dependency_2_1 = dependency_1
        node_dependency_2 = dependency_tree.add_leaf(dependency_2, node_composite_1)
        dependency_tree.add_leaf(dependency_2_1, node_dependency_2)
        # We don't need to add the unmodified dependency a second time.

        dependency_3 = make_dataid(name="ds2", resolution=250, calibration="reflectance", modifiers=tuple())
        dependency_tree.add_leaf(dependency_3, node_composite_1)
        return dependency_tree

    @staticmethod
    def _nodes_equal(node_list1, node_list2):
        names1 = [node.name for node in node_list1]
        names2 = [node.name for node in node_list2]
        return sorted(names1) == sorted(names2)

    def test_copy_preserves_all_nodes(self, dependency_tree):
        """Test that dependency tree copy preserves all nodes."""
        new_dependency_tree = dependency_tree.copy()
        assert dependency_tree.empty_node is new_dependency_tree.empty_node
        assert self._nodes_equal(dependency_tree.leaves(),
                                 new_dependency_tree.leaves())
        assert self._nodes_equal(dependency_tree.trunk(),
                                 new_dependency_tree.trunk())

        # make sure that we can get access to sub-nodes
        c13_id = make_cid(name="comp13")
        assert self._nodes_equal(dependency_tree.trunk(limit_nodes_to=[c13_id]),
                                 new_dependency_tree.trunk(limit_nodes_to=[c13_id]))

    def test_copy_preserves_unique_empty_node(self, dependency_tree):
        """Test that dependency tree copy preserves the uniqueness of the empty node."""
        new_dependency_tree = dependency_tree.copy()
        assert dependency_tree.empty_node is new_dependency_tree.empty_node

        assert dependency_tree._root.children[0].children[0].children[1] is dependency_tree.empty_node
        assert new_dependency_tree._root.children[0].children[0].children[1] is dependency_tree.empty_node

    def test_new_dependency_tree_preserves_unique_empty_node(self, dependency_tree):
        """Test that dependency tree instantiation preserves the uniqueness of the empty node."""
        new_dependency_tree = DependencyTree(None, None, None)
        assert dependency_tree.empty_node is new_dependency_tree.empty_node


class TestMissingDependencies:
    """Test the MissingDependencies exception."""

    def test_new_missing_dependencies(self):
        """Test new MissingDependencies."""
        from satpy.node import MissingDependencies
        error = MissingDependencies("bla")
        assert error.missing_dependencies == "bla"

    def test_new_missing_dependencies_with_message(self):
        """Test new MissingDependencies with a message."""
        from satpy.node import MissingDependencies
        error = MissingDependencies("bla", "This is a message")
        assert "This is a message" in str(error)


class TestMultipleResolutionSameChannelDependency:
    """Test that MODIS situations where the same channel is available at multiple resolution works."""

    def test_modis_overview_1000m(self):
        """Test a modis overview dependency calculation with resolution fixed to 1000m."""
        from satpy import DataQuery
        from satpy._config import PACKAGE_CONFIG_PATH
        from satpy.composites.core import GenericCompositor
        from satpy.dataset import DatasetDict
        from satpy.modifiers.geometry import SunZenithCorrector
        from satpy.readers.core.yaml_reader import FileYAMLReader

        config_file = os.path.join(PACKAGE_CONFIG_PATH, "readers", "modis_l1b.yaml")
        self.reader_instance = FileYAMLReader.from_config_files(config_file)

        overview = {"_satpy_id": make_dataid(name="overview"),
                    "name": "overview",
                    "optional_prerequisites": [],
                    "prerequisites": [DataQuery(name="1", modifiers=("sunz_corrected",)),
                                      DataQuery(name="2", modifiers=("sunz_corrected",)),
                                      DataQuery(name="31")],
                    "standard_name": "overview"}
        compositors = {"modis": DatasetDict()}
        compositors["modis"]["overview"] = GenericCompositor(**overview)

        modifiers = {"modis": {"sunz_corrected": (SunZenithCorrector,
                                                  {"optional_prerequisites": ["solar_zenith_angle"],
                                                   "name": "sunz_corrected",
                                                   "prerequisites": []})}}
        dep_tree = DependencyTree({"modis_l1b": self.reader_instance}, compositors, modifiers)
        dep_tree.populate_with_keys({"overview"}, DataQuery(resolution=1000))
        for key in dep_tree._all_nodes.keys():
            assert key.get("resolution", 1000) == 1000


class TestMultipleSensors:
    """Test cases where multiple sensors are available.

    This is what we are working with::

        None (No Data)
         +DataID(name='comp19')
         + +DataID(name='ds5', resolution=250, modifiers=('res_change',))
         + + +DataID(name='ds5', resolution=250, modifiers=())
         + + +__EMPTY_LEAF_SENTINEL__ (No Data)
         + +DataID(name='comp13')
         + + +DataID(name='ds5', resolution=250, modifiers=('res_change',))
         + + + +DataID(name='ds5', resolution=250, modifiers=())
         + + + +__EMPTY_LEAF_SENTINEL__ (No Data)
         + +DataID(name='ds2', resolution=250, calibration=<calibration.reflectance>, modifiers=())

    """

    @pytest.fixture
    def dependency_tree(self):
        """Create the test tree."""
        from satpy.composites.core import CompositeBase
        from satpy.dataset.data_dict import DatasetDict
        from satpy.modifiers import ModifierBase

        class _FakeCompositor(CompositeBase):
            def __init__(self, ret_val, *args, **kwargs):
                self.ret_val = ret_val
                super().__init__(*args, **kwargs)

            def __call__(self, *args, **kwargs):
                return self.ret_val

        class _FakeModifier(ModifierBase):
            def __init__(self, ret_val, *args, **kwargs):
                self.ret_val = ret_val
                super().__init__(*args, **kwargs)

            def __call__(self, *args, **kwargs):
                return self.ret_val

        comp1_sensor1 = _FakeCompositor(1, "comp1")
        comp1_sensor2 = _FakeCompositor(2, "comp1")
        # create the dictionary one element at a time to force "incorrect" order
        # (sensor2 comes before sensor1, but results should be alphabetical order)
        compositors = {}
        compositors["sensor2"] = s2_comps = DatasetDict()
        compositors["sensor1"] = s1_comps = DatasetDict()
        c1_s2_id = make_cid(name="comp1", resolution=1000)
        c1_s1_id = make_cid(name="comp1", resolution=500)
        s2_comps[c1_s2_id] = comp1_sensor2
        s1_comps[c1_s1_id] = comp1_sensor1

        modifiers = {}
        modifiers["sensor2"] = s2_mods = {}
        modifiers["sensor1"] = s1_mods = {}
        s2_mods["mod1"] = (_FakeModifier, {"ret_val": 2})
        s1_mods["mod1"] = (_FakeModifier, {"ret_val": 1})

        dependency_tree = DependencyTree({}, compositors, modifiers)
        # manually add a leaf so we don't have to mock a reader
        ds5 = make_dataid(name="ds5", resolution=250, modifiers=tuple())
        dependency_tree.add_leaf(ds5)
        return dependency_tree

    def test_compositor_loaded_sensor_order(self, dependency_tree):
        """Test that a compositor is loaded from the first alphabetical sensor."""
        dependency_tree.populate_with_keys({"comp1"})
        comp_nodes = dependency_tree.trunk()
        assert len(comp_nodes) == 1
        assert comp_nodes[0].name["resolution"] == 500

    def test_modifier_loaded_sensor_order(self, dependency_tree):
        """Test that a modifier is loaded from the first alphabetical sensor."""
        from satpy import DataQuery
        dq = DataQuery(name="ds5", modifiers=("mod1",))
        dependency_tree.populate_with_keys({dq})
        comp_nodes = dependency_tree.trunk()
        assert len(comp_nodes) == 1
        assert comp_nodes[0].data[0].ret_val == 1
