/**
 * Day 1 - Solution 4 (Full-Stack / Backend API Infrastructure - TypeScript)
 * Topic: O(1) Sliding-Window Counter Rate Limiter & HTTP Middleware Contract
 *
 * Problem:
 * Fixed-window rate limiters suffer from 2x boundary bursts, while sliding-log
 * limiters cost O(K) memory per client. A Sliding-Window Counter interpolates
 * the previous and current window counts in O(1) time and O(1) memory per key,
 * emitting IETF-aligned RateLimit headers for API gateways (Express/Fastify/Next).
 */

export interface RateLimiterOptions {
  readonly windowMs: number;
  readonly maxRequests: number;
  readonly maxTrackedKeys?: number;
}

export interface RateLimitDecision {
  readonly allowed: boolean;
  readonly remaining: number;
  readonly retryAfterSeconds: number;
  readonly headers: Readonly<Record<string, string>>;
}

interface WindowBucket {
  windowStart: number;
  prevCount: number;
  currCount: number;
}

export class SlidingWindowRateLimiter {
  private readonly buckets = new Map<string, WindowBucket>();
  private readonly windowMs: number;
  private readonly maxRequests: number;
  private readonly maxTrackedKeys: number;

  constructor(options: RateLimiterOptions) {
    if (options.windowMs <= 0 || options.maxRequests <= 0) {
      throw new RangeError("windowMs and maxRequests must be positive integers.");
    }
    this.windowMs = options.windowMs;
    this.maxRequests = options.maxRequests;
    this.maxTrackedKeys = options.maxTrackedKeys ?? 50_000;
  }

  public evaluate(clientKey: string, nowMs: number = Date.now()): RateLimitDecision {
    const currentWindow = Math.floor(nowMs / this.windowMs) * this.windowMs;
    let bucket = this.buckets.get(clientKey);

    if (!bucket) {
      this.evictOldestIfFull();
      bucket = { windowStart: currentWindow, prevCount: 0, currCount: 0 };
      this.buckets.set(clientKey, bucket);
    } else {
      // Refresh insertion order for O(1) LRU eviction via JS Map semantics
      this.buckets.delete(clientKey);
      this.buckets.set(clientKey, bucket);

      const elapsedWindows = (currentWindow - bucket.windowStart) / this.windowMs;
      if (elapsedWindows === 1) {
        bucket.prevCount = bucket.currCount;
        bucket.currCount = 0;
        bucket.windowStart = currentWindow;
      } else if (elapsedWindows > 1) {
        bucket.prevCount = 0;
        bucket.currCount = 0;
        bucket.windowStart = currentWindow;
      }
    }

    const elapsedInWindow = nowMs - currentWindow;
    const prevWeight = (this.windowMs - elapsedInWindow) / this.windowMs;
    const estimatedCount = bucket.prevCount * prevWeight + bucket.currCount;

    const allowed = estimatedCount + 1 <= this.maxRequests;
    if (allowed) {
      bucket.currCount += 1;
    }

    const postEstimate = bucket.prevCount * prevWeight + bucket.currCount;
    const remaining = Math.max(0, Math.floor(this.maxRequests - postEstimate));
    const resetMs = currentWindow + this.windowMs - nowMs;
    const retryAfterSeconds = allowed ? 0 : Math.max(1, Math.ceil(resetMs / 1000));

    return {
      allowed,
      remaining,
      retryAfterSeconds,
      headers: {
        "RateLimit-Limit": String(this.maxRequests),
        "RateLimit-Remaining": String(remaining),
        "RateLimit-Reset": String(Math.ceil(resetMs / 1000)),
        ...(allowed ? {} : { "Retry-After": String(retryAfterSeconds) }),
      },
    };
  }

  private evictOldestIfFull(): void {
    if (this.buckets.size >= this.maxTrackedKeys) {
      const oldestKey = this.buckets.keys().next().value;
      if (oldestKey !== undefined) {
        this.buckets.delete(oldestKey);
      }
    }
  }
}

// Self-verification test suite
const limiter = new SlidingWindowRateLimiter({ windowMs: 10_000, maxRequests: 4 });
const t0 = 1_700_000_000_000;

// Fill 4 requests in window 1 [t0, t0 + 10_000)
for (let i = 0; i < 4; i++) {
  const res = limiter.evaluate("ip:10.0.0.1", t0 + 1_000);
  if (!res.allowed) throw new Error(`Request ${i + 1} should be allowed`);
}
if (limiter.evaluate("ip:10.0.0.1", t0 + 2_000).allowed) {
  throw new Error("5th request in same window must be throttled");
}

// Halfway through window 2 (t0 + 15_000): prevWeight = 0.5 -> weighted count = 4 * 0.5 = 2 -> 2 requests allowed
const halfWindow1 = limiter.evaluate("ip:10.0.0.1", t0 + 15_000);
const halfWindow2 = limiter.evaluate("ip:10.0.0.1", t0 + 15_000);
const halfWindow3 = limiter.evaluate("ip:10.0.0.1", t0 + 15_000);
if (!halfWindow1.allowed || !halfWindow2.allowed || halfWindow3.allowed) {
  throw new Error("Sliding interpolation across boundary failed");
}
console.log(
  `[PASS] 04_sliding_window_rate_limiter_middleware | headers=${JSON.stringify(halfWindow3.headers)}`
);
