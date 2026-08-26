"""
Unit Tests for Localhost Dashboard Server
"""

import unittest
from aiohttp.test_utils import AioHTTPTestCase, unittest_run_loop
from src.dashboard.server import LocalhostDashboard


class TestDashboardServer(AioHTTPTestCase):

    async def get_application(self):
        dash = LocalhostDashboard()
        return dash.app

    @unittest_run_loop
    async def test_index_endpoint(self):
        resp = await self.client.get('/')
        self.assertEqual(resp.status, 200)
        text = await resp.text()
        self.assertIn("SUPATRADER", text)

    @unittest_run_loop
    async def test_status_endpoint(self):
        resp = await self.client.get('/api/status')
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        self.assertIn("status", data)

    @unittest_run_loop
    async def test_bars_endpoint(self):
        resp = await self.client.get('/api/bars?symbol=BTC')
        self.assertEqual(resp.status, 200)
        bars = await resp.json()
        self.assertIsInstance(bars, list)


if __name__ == '__main__':
    unittest.main()
