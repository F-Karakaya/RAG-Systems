import time
import functools
import hashlib

# Simple in-memory cache
class RetrievalCache:
    def __init__(self):
        self.cache = {}

    def get(self, query):
        k = hashlib.sha256(query.encode()).hexdigest()
        return self.cache.get(k)

    def set(self, query, result):
        k = hashlib.sha256(query.encode()).hexdigest()
        self.cache[k] = result

def simulated_retrieval(query):
    time.sleep(0.5) # Simulate Network/DB Latency
    return f"Results for {query}"

def optimized_retrieval(query, cache):
    cached = cache.get(query)
    if cached:
        return cached, True
    
    res = simulated_retrieval(query)
    cache.set(query, res)
    return res, False

def benchmark_latency():
    queries = ["What is quantum cooling?", "Explain Aether Protocol", "What is quantum cooling?", "Nexus-9 specs", "Explain Aether Protocol"]
    cache = RetrievalCache()
    
    total_time = 0
    print(f"{'Query':<30} | {'Cached?':<10} | {'Time (s)':<10}")
    print("-" * 55)
    
    times = []
    
    for q in queries:
        start = time.time()
        res, is_cached = optimized_retrieval(q, cache)
        dur = time.time() - start
        times.append(dur)
        print(f"{q:<30} | {str(is_cached):<10} | {dur:.4f}")
        
    print("-" * 55)
    print(f"Average Latency: {sum(times)/len(times):.4f}s")
    print(f"Latency w/o Cache (Est): {0.5 * len(queries):.4f}s")

if __name__ == "__main__":
    benchmark_latency()
