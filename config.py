from pathlib import Path
OUT = Path(__file__).parent / 'results'
DELTA = .05
SEEDS = range(100, 110)
FREQUENCY_SEEDS = range(1000, 1100)
RUN_FREQUENCY = True
RUN_UNCAPPED = False
CAP = 2_000_000  
CHUNK = 100_000
TRACE_EVERY = 1000
