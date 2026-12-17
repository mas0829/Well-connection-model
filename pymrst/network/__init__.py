"""Data-driven interwell network surrogate models (MRST ``modules/network-models``)."""

from pymrst.network.gpsnet import GPSNet, gpsnet_simulation_setup
from pymrst.network.network import Network, NetworkGraph

__all__ = [
    "NetworkGraph",
    "Network",
    "GPSNet",
    "gpsnet_simulation_setup",
]
