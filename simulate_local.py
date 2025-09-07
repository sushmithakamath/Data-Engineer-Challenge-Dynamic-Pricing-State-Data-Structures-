import numpy as np
from duopoly import p, SeasonState
import time


class CompetitionSimulator:
    
    def __init__(self, n_seasons: int = 5, n_periods_per_season: int = 20, random_seed: int = 42):
        self.n_seasons = n_seasons
        self.n_periods_per_season = n_periods_per_season
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        self.base_demand = 10.0
        self.price_sensitivity = -0.3
        self.competitor_base_price = 12.0
        self.competitor_noise = 1.5
        
        self.results = {
            'seasons': [],
            'periods': [],
            'my_prices': [],
            'competitor_prices': [],
            'demands': [],
            'revenues': [],
            'competitor_capacities': [],
            'response_times': []
        }
    
    def generate_competitor_price(self, season: int, period: int) -> float:
        seasonal_trend = 2.0 * np.sin(season * 0.5)
        period_trend = 0.1 * np.sin(period * 0.2)
        noise = np.random.normal(0, self.competitor_noise)
        return max(1.0, self.competitor_base_price + seasonal_trend + period_trend + noise)
    
    def generate_competitor_capacity(self, season: int, period: int) -> bool:
        if period < 10:
            return True
        elif period < 80:
            return np.random.random() > 0.1
        else:
            return np.random.random() > 0.3
    
    def calculate_demand(self, my_price: float, competitor_price: float, 
                        competitor_has_capacity: bool, season: int, period: int) -> float:
        
        if competitor_has_capacity:
            price_ratio = my_price / competitor_price
            demand = self.base_demand * (1 + self.price_sensitivity * (price_ratio - 1))
        else:
            demand = self.base_demand * 1.3
        
        seasonal_factor = 1 + 0.3 * np.sin(season * 0.3)
        period_factor = 1 + 0.1 * np.sin(period * 0.1)
        demand *= seasonal_factor * period_factor
        
        noise = np.random.normal(0, 0.8)
        demand += noise
        
        return max(0.1, demand)
    
    def run_simulation(self) -> dict:
        print(f"Running competition simulation: {self.n_seasons} seasons × {self.n_periods_per_season} periods")
        
        information_dump = None
        
        for season in range(1, self.n_seasons + 1):
            print(f"\n--- Season {season} ---")
            
            season_prices_history = []
            season_demand_history = []
            
            for period in range(1, self.n_periods_per_season + 1):
                competitor_has_capacity = self.generate_competitor_capacity(season, period)
                competitor_price = self.generate_competitor_price(season, period)
                
                if period == 1:
                    prices_historical = None
                    demand_historical = None
                else:
                    prices_historical = np.array([
                        season_prices_history,
                        [self.generate_competitor_price(season, p) for p in range(1, period)]
                    ])
                    demand_historical = np.array(season_demand_history)
                
                start_time = time.time()
                
                my_price, information_dump = p(
                    current_selling_season=season,
                    selling_period_in_current_season=period,
                    prices_historical_in_current_season=prices_historical,
                    demand_historical_in_current_season=demand_historical,
                    competitor_has_capacity_current_period_in_current_season=competitor_has_capacity,
                    information_dump=information_dump
                )
                
                response_time = time.time() - start_time
                
                demand = self.calculate_demand(my_price, competitor_price, competitor_has_capacity, season, period)
                revenue = my_price * demand
                
                season_prices_history.append(my_price)
                season_demand_history.append(demand)
                
                self.results['seasons'].append(season)
                self.results['periods'].append(period)
                self.results['my_prices'].append(my_price)
                self.results['competitor_prices'].append(competitor_price)
                self.results['demands'].append(demand)
                self.results['revenues'].append(revenue)
                self.results['competitor_capacities'].append(competitor_has_capacity)
                self.results['response_times'].append(response_time)
                
                if period % 10 == 0 or period <= 3:
                    capacity_status = "✓" if competitor_has_capacity else "✗"
                    print(f"  Period {period:2d}: Price={my_price:6.2f}, Demand={demand:5.2f}, "
                          f"Revenue={revenue:6.2f}, Comp={competitor_price:6.2f}({capacity_status}), "
                          f"Time={response_time*1000:4.1f}ms")
        
        return self.analyze_results()
    
    def analyze_results(self) -> dict:
        results = self.results
        
        total_revenue = sum(results['revenues'])
        avg_price = np.mean(results['my_prices'])
        avg_demand = np.mean(results['demands'])
        avg_response_time = np.mean(results['response_times'])
        max_response_time = max(results['response_times'])
        
        price_volatility = np.std(results['my_prices'])
        
        no_capacity_periods = sum(1 for cap in results['competitor_capacities'] if not cap)
        
        season_revenues = {}
        for i, season in enumerate(results['seasons']):
            if season not in season_revenues:
                season_revenues[season] = 0
            season_revenues[season] += results['revenues'][i]
        
        performance_ok = avg_response_time <= 0.2 and max_response_time <= 5.0
        
        analysis = {
            'total_revenue': total_revenue,
            'avg_price': avg_price,
            'avg_demand': avg_demand,
            'avg_response_time': avg_response_time,
            'max_response_time': max_response_time,
            'price_volatility': price_volatility,
            'no_capacity_periods': no_capacity_periods,
            'season_revenues': season_revenues,
            'performance_ok': performance_ok,
            'raw_results': results
        }
        
        return analysis
    
    def print_analysis(self, analysis: dict):
        print("\n" + "="*60)
        print("SIMULATION ANALYSIS")
        print("="*60)
        
        print(f"Total Revenue:      ${analysis['total_revenue']:.2f}")
        print(f"Average Price:      ${analysis['avg_price']:.2f}")
        print(f"Average Demand:     {analysis['avg_demand']:.2f}")
        print(f"Price Volatility:   {analysis['price_volatility']:.2f}")
        print(f"No-capacity periods: {analysis['no_capacity_periods']}")
        
        print(f"\nPerformance:")
        print(f"Avg Response Time:  {analysis['avg_response_time']*1000:.1f}ms")
        print(f"Max Response Time:  {analysis['max_response_time']*1000:.1f}ms")
        print(f"Performance OK:     {'✓' if analysis['performance_ok'] else '✗'}")
        
        print(f"\nRevenue by Season:")
        for season, revenue in analysis['season_revenues'].items():
            print(f"  Season {season}: ${revenue:.2f}")
        
        if not analysis['performance_ok']:
            print(f"\n⚠️  Performance issue detected!")
            if analysis['avg_response_time'] > 0.2:
                print(f"   Average response time {analysis['avg_response_time']*1000:.1f}ms > 200ms")
            if analysis['max_response_time'] > 5.0:
                print(f"   Max response time {analysis['max_response_time']*1000:.1f}ms > 5000ms")


def test_basic_functionality():
    print("Testing basic pricing function...")
    
    price1, state = p(1, 1, None, None, True)
    print(f"First call: price={price1}, state type={type(state).__name__}")
    
    prices_hist = np.array([[price1], [12.0]])
    demand_hist = np.array([8.0])
    
    price2, state = p(1, 2, prices_hist, demand_hist, True, state)
    print(f"Second call: price={price2}")
    
    price3, state = p(1, 3, 
                     np.array([[price1, price2], [12.0, 11.5]]), 
                     np.array([8.0, 7.5]), 
                     False, state)
    print(f"Third call (competitor no capacity): price={price3}")
    
    print("✓ Basic functionality test passed\n")


def test_season_transition():
    print("Testing season transitions...")
    
    state = None
    for season in [1, 1, 2, 2, 3]:
        period = 1 if season != 1 or state is None else 2
        price, state = p(season, period, None, None, True, state)
        print(f"Season {season}, Period {period}: price={price:.2f}, state.season={state.current_season}")
    
    print("✓ Season transition test passed\n")


def main():
    print("DYNAMIC PRICING COMPETITION - LOCAL SIMULATION")
    print("=" * 50)
    
    test_basic_functionality()
    test_season_transition()
    
    print("Running full competition simulation...")
    simulator = CompetitionSimulator(n_seasons=3, n_periods_per_season=25)
    analysis = simulator.run_simulation()
    simulator.print_analysis(analysis)
    
    if analysis['performance_ok']:
        print("\n🎉 Implementation ready for competition!")
    else:
        print("\n⚠️  Performance improvements needed before submission")


if __name__ == "__main__":
    main()