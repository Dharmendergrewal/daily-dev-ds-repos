/**
 * Day 1 - Solution 5 (Full-Stack / Frontend React State Architecture - TypeScript)
 * Topic: Optimistic Async Query Cache Store (useSyncExternalStore Compatible)
 *
 * Problem:
 * Modern React applications (React 18/19 useSyncExternalStore) need concurrent
 * request deduplication, stale-time TTL caching, and instant optimistic UI
 * updates with deterministic rollback when a backend mutation fails.
 */

export type Listener = () => void;

export interface CacheEntry<T> {
  readonly data: T;
  readonly updatedAt: number;
}

export class OptimisticQueryStore {
  private readonly cache = new Map<string, CacheEntry<unknown>>();
  private readonly inflight = new Map<string, Promise<unknown>>();
  private readonly listeners = new Map<string, Set<Listener>>();

  /** Compatible directly with React's useSyncExternalStore(subscribe, getSnapshot). */
  public subscribe(key: string, listener: Listener): () => void {
    let bucket = this.listeners.get(key);
    if (!bucket) {
      bucket = new Set();
      this.listeners.set(key, bucket);
    }
    bucket.add(listener);
    return () => {
      bucket.delete(listener);
      if (bucket.size === 0) this.listeners.delete(key);
    };
  }

  public getSnapshot<T>(key: string): T | undefined {
    return this.cache.get(key)?.data as T | undefined;
  }

  /** Deduplicates concurrent fetches for the same key and respects staleTimeMs TTL. */
  public async fetchQuery<T>(
    key: string,
    fetcher: () => Promise<T>,
    staleTimeMs: number = 5_000,
    nowMs: number = Date.now()
  ): Promise<T> {
    const cached = this.cache.get(key);
    if (cached && nowMs - cached.updatedAt < staleTimeMs) {
      return cached.data as T;
    }

    const active = this.inflight.get(key);
    if (active) {
      return active as Promise<T>;
    }

    const request = fetcher()
      .then((result) => {
        this.setQueryData(key, result);
        return result;
      })
      .finally(() => {
        this.inflight.delete(key);
      });

    this.inflight.set(key, request);
    return request;
  }

  public setQueryData<T>(key: string, data: T, nowMs: number = Date.now()): void {
    this.cache.set(key, { data, updatedAt: nowMs });
    this.emit(key);
  }

  /** Applies an optimistic state update immediately and rolls back atomically on error. */
  public async mutateOptimistic<T, R>(
    key: string,
    optimisticUpdater: (current: T | undefined) => T,
    mutationFn: () => Promise<R>
  ): Promise<R> {
    const previousEntry = this.cache.get(key);
    const optimisticValue = optimisticUpdater(previousEntry?.data as T | undefined);
    this.setQueryData(key, optimisticValue);

    try {
      return await mutationFn();
    } catch (error) {
      if (previousEntry) {
        this.cache.set(key, previousEntry);
      } else {
        this.cache.delete(key);
      }
      this.emit(key);
      throw error;
    }
  }

  private emit(key: string): void {
    const subs = this.listeners.get(key);
    if (!subs) return;
    for (const listener of subs) {
      listener();
    }
  }
}

// Self-verification test suite
async function verifyStore(): Promise<void> {
  const store = new OptimisticQueryStore();
  let networkCalls = 0;
  let renderNotifications = 0;

  const unsub = store.subscribe("todos", () => {
    renderNotifications += 1;
  });

  // 1. Concurrent request deduplication
  const slowFetch = () =>
    new Promise<string[]>((resolve) =>
      setTimeout(() => {
        networkCalls += 1;
        resolve(["ship-api"]);
      }, 10)
    );

  const [r1, r2] = await Promise.all([
    store.fetchQuery("todos", slowFetch),
    store.fetchQuery("todos", slowFetch),
  ]);
  if (networkCalls !== 1 || r1.length !== 1 || r2.length !== 1) {
    throw new Error(`Expected 1 deduplicated fetch, got ${networkCalls}`);
  }

  // 2. Optimistic update + deterministic rollback on server failure
  let rolledBackCorrectly = false;
  try {
    await store.mutateOptimistic<string[], void>(
      "todos",
      (curr = []) => [...curr, "optimistic-item"],
      async () => {
        if (store.getSnapshot<string[]>("todos")?.length !== 2) {
          throw new Error("Optimistic snapshot not visible during flight");
        }
        throw new Error("500_UPSTREAM_TIMEOUT");
      }
    );
  } catch {
    rolledBackCorrectly = store.getSnapshot<string[]>("todos")?.length === 1;
  }

  unsub();
  if (!rolledBackCorrectly || renderNotifications !== 3) {
    throw new Error(
      `Rollback or notification check failed (rolledBack=${rolledBackCorrectly}, notifications=${renderNotifications})`
    );
  }
  console.log(
    `[PASS] 05_optimistic_query_cache_store | dedupCalls=${networkCalls}, notifications=${renderNotifications}`
  );
}

await verifyStore();
