"""Commands to the car: the packet, the steering range, and that the car stops when the program is silent."""

import socket
import time
import unittest

import helpers  # noqa: F401  (finds src/)
from car_link import CarConfig, CarLink, build_packet


class Packet(unittest.TestCase):
    def test_places_of_the_values_and_checksum(self):
        p = build_packet(0x90, 0xA0)
        self.assertEqual((len(p), p[9], p[10]), (16, 0x90, 0xA0))
        self.assertEqual(p[14], p[9] ^ p[10] ^ p[11])

    def test_values_outside_a_byte_are_cut(self):
        p = build_packet(400, -20)
        self.assertEqual((p[9], p[10]), (255, 0))


class Link(unittest.TestCase):
    def setUp(self):
        self.car = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.car.bind(("127.0.0.1", 0))
        self.car.settimeout(1.0)
        self.link = CarLink(CarConfig(car_ip="127.0.0.1", control_port=self.car.getsockname()[1],
                                      steer_span=96, steer_span_left=80, throttle_start=150, throttle_max=194))

    def tearDown(self):
        self.link.close()
        self.car.close()

    def newest(self, seconds):
        end, p = time.time() + seconds, None
        while time.time() < end:
            p = self.car.recv(64)
        return p

    def test_steering_range_of_both_sides(self):
        self.assertEqual([self.link.steer_byte(w) for w in (0, 50, 100, 130, -9)], [48, 128, 224, 224, 48])

    def test_a_command_arrives(self):
        self.link.drive_raw(200, 160)
        p = self.newest(0.15)
        self.assertEqual((p[9], p[10]), (200, 160))

    def test_the_car_stops_when_the_program_hangs(self):
        self.link.drive_raw(200, 160)
        self.assertEqual(self.newest(0.7)[10], 128)


if __name__ == "__main__":
    unittest.main()
