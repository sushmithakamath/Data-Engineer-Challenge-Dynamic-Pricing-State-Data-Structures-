import unittest
import numpy as np
import tempfile
import os
from duopoly import RingBuffer, OnlineStats, SeasonState, p


class TestRingBuffer(unittest.TestCase):
    
    def test_empty_buffer(self):
        buffer = RingBuffer(5)
        self.assertEqual(buffer.size, 0)
        self.assertEqual(len(buffer.get_recent()), 0)
        self.assertEqual(buffer.mean(), 0.0)
        self.assertTrue(np.isnan(buffer.last()))
    
    def test_partial_fill(self):
        buffer = RingBuffer(5)
        buffer.append(1.0)
        buffer.append(2.0)
        buffer.append(3.0)
        
        self.assertEqual(buffer.size, 3)
        np.testing.assert_array_equal(buffer.get_recent(), [1.0, 2.0, 3.0])
        self.assertEqual(buffer.mean(), 2.0)
        self.assertEqual(buffer.last(), 3.0)
    
    def test_full_buffer(self):
        buffer = RingBuffer(3)
        for i in range(3):
            buffer.append(float(i + 1))
        
        self.assertEqual(buffer.size, 3)
        np.testing.assert_array_equal(buffer.get_recent(), [1.0, 2.0, 3.0])
        self.assertEqual(buffer.last(), 3.0)
    
    def test_buffer_rollover(self):
        buffer = RingBuffer(3)
        for i in range(5):
            buffer.append(float(i + 1))
        
        self.assertEqual(buffer.size, 3)
        np.testing.assert_array_equal(buffer.get_recent(), [3.0, 4.0, 5.0])
        self.assertEqual(buffer.mean(), 4.0)
        self.assertEqual(buffer.last(), 5.0)
    
    def test_get_recent_n(self):
        buffer = RingBuffer(5)
        for i in range(7):
            buffer.append(float(i + 1))
        
        np.testing.assert_array_equal(buffer.get_recent(3), [5.0, 6.0, 7.0])
        np.testing.assert_array_equal(buffer.get_recent(2), [6.0, 7.0])
        np.testing.assert_array_equal(buffer.get_recent(), [3.0, 4.0, 5.0, 6.0, 7.0])


class TestOnlineStats(unittest.TestCase):
    
    def test_empty_stats(self):
        stats = OnlineStats()
        self.assertEqual(stats.n, 0)
        self.assertEqual(stats.mean, 0.0)
        self.assertEqual(stats.variance(), 0.0)
        self.assertEqual(stats.std(), 0.0)
    
    def test_single_value(self):
        stats = OnlineStats()
        stats.update(5.0)
        
        self.assertEqual(stats.n, 1)
        self.assertEqual(stats.mean, 5.0)
        self.assertEqual(stats.variance(), 0.0)
    
    def test_multiple_values(self):
        stats = OnlineStats()
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        
        for val in values:
            stats.update(val)
        
        self.assertEqual(stats.n, 5)
        self.assertEqual(stats.mean, 3.0)
        self.assertAlmostEqual(stats.variance(), 2.5, places=5)
        self.assertAlmostEqual(stats.std(), np.sqrt(2.5), places=5)
    
    def test_nan_handling(self):
        stats = OnlineStats()
        stats.update(1.0)
        stats.update(np.nan)
        stats.update(3.0)
        
        self.assertEqual(stats.n, 2)
        self.assertEqual(stats.mean, 2.0)


class TestSeasonState(unittest.TestCase):
    
    def test_initial_state(self):
        state = SeasonState(buffer_size=10)
        
        self.assertEqual(state.current_season, 0)
        self.assertEqual(state.current_period, 0)
        self.assertEqual(state.base_price, 10.0)
        self.assertEqual(state.price_bounds, (0.1, 100.0))
        self.assertEqual(state.my_prices.capacity, 10)
        self.assertTrue(state.last_competitor_capacity)
    
    def test_season_reset(self):
        state = SeasonState()
        state.current_season = 5
        state.current_period = 50
        
        state.reset_for_new_season(10)
        
        self.assertEqual(state.current_season, 10)
        self.assertEqual(state.current_period, 0)
    
    def test_period_update(self):
        state = SeasonState(buffer_size=5)
        
        state.update_period(
            period=2,
            my_price=12.0,
            competitor_price=11.5,
            demand=8.0,
            competitor_has_capacity=True
        )
        
        self.assertEqual(state.current_period, 2)
        self.assertTrue(state.last_competitor_capacity)
        self.assertEqual(state.my_prices.size, 1)
        self.assertEqual(state.competitor_prices.size, 1)
        self.assertEqual(state.demands.size, 1)
        self.assertEqual(state.demand_stats.n, 1)
        self.assertEqual(state.revenue_stats.n, 1)


class TestPricingFunction(unittest.TestCase):
    
    def test_first_period_first_season(self):
        price, state = p(
            current_selling_season=1,
            selling_period_in_current_season=1,
            prices_historical_in_current_season=None,
            demand_historical_in_current_season=None,
            competitor_has_capacity_current_period_in_current_season=True
        )
        
        self.assertEqual(price, 10.0)
        self.assertIsInstance(state, SeasonState)
        self.assertEqual(state.current_season, 1)
        self.assertEqual(state.current_period, 1)
    
    def test_second_period_with_history(self):
        prices_hist = np.array([[10.0], [12.0]])
        demand_hist = np.array([8.0])
        
        price, state = p(
            current_selling_season=1,
            selling_period_in_current_season=2,
            prices_historical_in_current_season=prices_hist,
            demand_historical_in_current_season=demand_hist,
            competitor_has_capacity_current_period_in_current_season=True
        )
        
        self.assertLess(price, 12.0)
        self.assertGreater(price, 0.1)
        self.assertEqual(state.current_period, 2)
    
    def test_competitor_no_capacity(self):
        prices_hist = np.array([[10.0], [12.0]])
        demand_hist = np.array([8.0])
        
        price, state = p(
            current_selling_season=1,
            selling_period_in_current_season=2,
            prices_historical_in_current_season=prices_hist,
            demand_historical_in_current_season=demand_hist,
            competitor_has_capacity_current_period_in_current_season=False
        )
        
        self.assertGreater(price, 12.0)
    
    def test_season_transition(self):
        state = SeasonState()
        state.current_season = 1
        state.current_period = 50
        
        price, new_state = p(
            current_selling_season=2,
            selling_period_in_current_season=1,
            prices_historical_in_current_season=None,
            demand_historical_in_current_season=None,
            competitor_has_capacity_current_period_in_current_season=True,
            information_dump=state
        )
        
        self.assertEqual(new_state.current_season, 2)
        self.assertEqual(new_state.current_period, 1)
    
    def test_price_bounds(self):
        state = SeasonState()
        state.base_price = 200.0
        
        price, _ = p(
            current_selling_season=1,
            selling_period_in_current_season=1,
            prices_historical_in_current_season=None,
            demand_historical_in_current_season=None,
            competitor_has_capacity_current_period_in_current_season=True,
            information_dump=state
        )
        
        self.assertLessEqual(price, 100.0)
        self.assertGreaterEqual(price, 0.1)
    
    def test_multiple_periods_same_season(self):
        state = None
        prices = []
        
        for period in range(1, 6):
            if period == 1:
                prices_hist = None
                demand_hist = None
            else:
                prices_hist = np.array([prices, [p + np.random.normal(0, 0.5) for p in prices]])
                demand_hist = np.array([8.0 + np.random.normal(0, 1.0) for _ in prices])
            
            price, state = p(
                current_selling_season=1,
                selling_period_in_current_season=period,
                prices_historical_in_current_season=prices_hist,
                demand_historical_in_current_season=demand_hist,
                competitor_has_capacity_current_period_in_current_season=True,
                information_dump=state
            )
            
            prices.append(price)
            self.assertGreater(price, 0.1)
            self.assertLess(price, 100.0)
        
        self.assertEqual(len(prices), 5)
        self.assertEqual(state.current_season, 1)
        self.assertEqual(state.current_period, 5)


class TestEdgeCases(unittest.TestCase):
    
    def test_empty_price_history(self):
        prices_hist = np.array([[], []]).reshape(2, 0)
        demand_hist = np.array([])
        
        price, state = p(
            current_selling_season=1,
            selling_period_in_current_season=2,
            prices_historical_in_current_season=prices_hist,
            demand_historical_in_current_season=demand_hist,
            competitor_has_capacity_current_period_in_current_season=True
        )
        
        self.assertEqual(price, 10.0)
    
    def test_single_competitor_row(self):
        prices_hist = np.array([[10.0, 11.0]])
        demand_hist = np.array([8.0, 7.5])
        
        price, state = p(
            current_selling_season=1,
            selling_period_in_current_season=3,
            prices_historical_in_current_season=prices_hist,
            demand_historical_in_current_season=demand_hist,
            competitor_has_capacity_current_period_in_current_season=True
        )
        
        self.assertGreater(price, 0.1)
        self.assertLess(price, 100.0)
    
    def test_nan_in_prices(self):
        prices_hist = np.array([[10.0, np.nan], [12.0, np.nan]])
        demand_hist = np.array([8.0, np.nan])
        
        price, state = p(
            current_selling_season=1,
            selling_period_in_current_season=3,
            prices_historical_in_current_season=prices_hist,
            demand_historical_in_current_season=demand_hist,
            competitor_has_capacity_current_period_in_current_season=True
        )
        
        self.assertGreater(price, 0.1)
        self.assertLess(price, 100.0)


if __name__ == '__main__':
    unittest.main()