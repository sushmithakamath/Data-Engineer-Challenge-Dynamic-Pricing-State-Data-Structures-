import numpy as np
from typing import Optional, Dict, Any, Union, Tuple
import pickle
import os


class RingBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.data = np.full(capacity, np.nan)
        self.index = 0
        self.size = 0
    
    def append(self, value: float) -> None:
        self.data[self.index] = value
        self.index = (self.index + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1
    
    def get_recent(self, n: int = None) -> np.ndarray:
        if self.size == 0:
            return np.array([])
        if n is None:
            n = self.size
        n = min(n, self.size)
        
        if self.size < self.capacity:
            return self.data[max(0, self.size - n):self.size]
        else:
            start_idx = (self.index - n) % self.capacity
            if start_idx < self.index:
                return self.data[start_idx:self.index]
            else:
                return np.concatenate([self.data[start_idx:], self.data[:self.index]])
    
    def get_all(self) -> np.ndarray:
        if self.size == 0:
            return np.array([])
        if self.size < self.capacity:
            return self.data[:self.size]
        return np.concatenate([self.data[self.index:], self.data[:self.index]])
    
    def mean(self, n: int = None) -> float:
        recent = self.get_recent(n)
        return np.nanmean(recent) if len(recent) > 0 else 0.0
    
    def last(self) -> float:
        if self.size == 0:
            return np.nan
        return self.data[(self.index - 1) % self.capacity]


class OnlineStats:
    def __init__(self):
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
    
    def update(self, value: float) -> None:
        if np.isnan(value):
            return
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        delta2 = value - self.mean
        self.m2 += delta * delta2
    
    def variance(self) -> float:
        if self.n < 2:
            return 0.0
        return self.m2 / (self.n - 1)
    
    def std(self) -> float:
        return np.sqrt(self.variance())


class SeasonState:
    def __init__(self, buffer_size: int = 30):
        self.my_prices = RingBuffer(buffer_size)
        self.competitor_prices = RingBuffer(buffer_size)
        self.demands = RingBuffer(buffer_size)
        self.demand_stats = OnlineStats()
        self.revenue_stats = OnlineStats()
        
        self.current_season = 0
        self.current_period = 0
        self.last_competitor_capacity = True
        
        self.base_price = 10.0
        self.price_bounds = (0.1, 100.0)
    
    def reset_for_new_season(self, season: int):
        self.current_season = season
        self.current_period = 0
    
    def update_period(self, 
                     period: int,
                     my_price: float = None,
                     competitor_price: float = None, 
                     demand: float = None,
                     competitor_has_capacity: bool = True):
        
        self.current_period = period
        self.last_competitor_capacity = competitor_has_capacity
        
        if my_price is not None:
            self.my_prices.append(my_price)
        
        if competitor_price is not None:
            self.competitor_prices.append(competitor_price)
        
        if demand is not None:
            self.demands.append(demand)
            self.demand_stats.update(demand)
            
            if my_price is not None:
                revenue = my_price * demand
                self.revenue_stats.update(revenue)


def calculate_price(state: SeasonState, 
                   competitor_has_capacity: bool,
                   prices_historical: np.ndarray = None,
                   demand_historical: np.ndarray = None) -> float:
    
    if state.current_period == 1:
        price = state.base_price
    else:
        price = state.base_price
        
        if prices_historical is not None and prices_historical.shape[1] > 0:
            my_prices = prices_historical[0, :]
            competitor_prices = prices_historical[1, :] if prices_historical.shape[0] > 1 else None
            
            if competitor_prices is not None:
                latest_competitor_price = competitor_prices[-1]
                if not np.isnan(latest_competitor_price):
                    if competitor_has_capacity:
                        price = latest_competitor_price * 0.95
                    else:
                        price = latest_competitor_price * 1.1
        
        if demand_historical is not None and len(demand_historical) > 0:
            recent_demand = np.nanmean(demand_historical[-5:])
            if not np.isnan(recent_demand) and competitor_has_capacity:
                demand_factor = min(1.5, max(0.7, recent_demand / 10.0))
                price *= demand_factor
        
        if state.demands.size >= 3:
            recent_demands = state.demands.get_recent(3)
            if len(recent_demands) >= 2:
                demand_trend = np.diff(recent_demands)
                if len(demand_trend) > 0:
                    trend_factor = 1.0 + (np.mean(demand_trend) * 0.05)
                    price *= max(0.8, min(1.2, trend_factor))
    
    price = np.clip(price, state.price_bounds[0], state.price_bounds[1])
    
    return float(price)


def p(
    current_selling_season: int,
    selling_period_in_current_season: int,
    prices_historical_in_current_season: Union[np.ndarray, None],
    demand_historical_in_current_season: Union[np.ndarray, None],
    competitor_has_capacity_current_period_in_current_season: bool,
    information_dump: Optional[Any] = None,
) -> Tuple[float, Any]:
    
    if information_dump is None:
        state = SeasonState()
    else:
        state = information_dump
    
    if state.current_season != current_selling_season:
        state.reset_for_new_season(current_selling_season)
    
    if selling_period_in_current_season > 1:
        my_price = None
        competitor_price = None
        demand = None
        
        if prices_historical_in_current_season is not None:
            if prices_historical_in_current_season.shape[1] > 0:
                my_price = prices_historical_in_current_season[0, -1]
                if prices_historical_in_current_season.shape[0] > 1:
                    competitor_price = prices_historical_in_current_season[1, -1]
        
        if demand_historical_in_current_season is not None:
            if len(demand_historical_in_current_season) > 0:
                demand = demand_historical_in_current_season[-1]
        
        state.update_period(
            selling_period_in_current_season,
            my_price=my_price,
            competitor_price=competitor_price,
            demand=demand,
            competitor_has_capacity=competitor_has_capacity_current_period_in_current_season
        )
    else:
        state.update_period(
            selling_period_in_current_season,
            competitor_has_capacity=competitor_has_capacity_current_period_in_current_season
        )
    
    new_price = calculate_price(
        state,
        competitor_has_capacity_current_period_in_current_season,
        prices_historical_in_current_season,
        demand_historical_in_current_season
    )
    
    return new_price, state