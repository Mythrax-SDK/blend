# SPDX-License-Identifier: GPL-3.0-only
import unittest
from unittest.mock import patch

from live_spectrogram import default_monitor, select_monitor


def sink(name, state="RUNNING"):
    return {"name": name, "monitor_source": name + ".monitor", "state": state}


def node(node_id, name):
    return {"id": node_id, "type": "PipeWire:Interface:Node", "info": {"props": {"node.name": name}}}


def link(source, dest, state="active"):
    return {"type": "PipeWire:Interface:Link",
            "info": {"output-node-id": source, "input-node-id": dest, "state": state}}


class MonitorRoutingTests(unittest.TestCase):
    def test_native_output_link_overrides_both_real_and_virtual_defaults(self):
        headset = dict(sink("headset"), properties={"node.name": "bluez_output.1"}, monitor_source="headset-tap")
        sinks = [sink("speaker"), sink("easyeffects_sink"), headset]
        graph = [node(11, "ee_soe_output_level"), node(12, "ee_sie_output_level"),
                 node(13, "easyeffects_source"), node(21, "speaker"), node(22, "bluez_output.1"),
                 link(11, 22), link(11, 22), link(12, 21), link(11, 13), link(11, 21, "error")]
        for default in ("speaker", "easyeffects_sink"):
            with self.subTest(default=default):
                self.assertEqual(select_monitor(sinks, default, graph), "headset-tap")
        graph.append(link(11, 21))
        with self.assertRaisesRegex(SystemExit, "--source"):
            select_monitor(sinks, "speaker", graph)

    def test_idle_or_running_sinks_do_not_establish_an_effects_route(self):
        for state in ("RUNNING", "SUSPENDED"):
            sinks = [sink("easyeffects_sink"), sink("headset", state), sink("speaker", state)]
            with self.subTest(state=state), self.assertRaisesRegex(SystemExit, "--source"):
                select_monitor(sinks, "easyeffects_sink", [])
            self.assertEqual(select_monitor(sinks[:2], "easyeffects_sink", []), "headset.monitor")

    def test_pulse_default_without_pipewire_graph(self):
        responses = ['[{"name":"speaker","monitor_source":"actual-tap"},'
                     '{"name":"headset","monitor_source":"headset.monitor"}]', "speaker\n",
                     FileNotFoundError("pw-dump")]
        with patch("live_spectrogram.subprocess.check_output", side_effect=responses):
            self.assertEqual(default_monitor(), "actual-tap")


if __name__ == "__main__":
    unittest.main()
