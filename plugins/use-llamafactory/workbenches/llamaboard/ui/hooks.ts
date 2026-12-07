/** Polling, element width, stored state and the page language, the things every view needs. */
import { useCallback, useEffect, useRef, useState } from "react";

export type Loaded<T> = { state: "loading" } | { state: "failed"; error: string } | { state: "ready"; value: T };

/**
 * Loads `fetcher` now and again every `intervalMs` while the page is visible (0: once). A failed
 * refresh keeps the last value on screen; only a first load that fails shows as failed.
 */
export function usePoll<T>(fetcher: () => Promise<T>, intervalMs: number, deps: readonly unknown[]): [Loaded<T>, () => void] {
  const [loaded, setLoaded] = useState<Loaded<T>>({ state: "loading" });
  const latest = useRef(fetcher);
  latest.current = fetcher;
  const [tick, setTick] = useState(0);
  const refresh = useCallback(() => setTick((n) => n + 1), []);
  useEffect(() => {
    let live = true;
    let inFlight = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    // One timer at a time; a hidden page skips its turn and asks again next interval.
    const schedule = () => {
      if (timer) clearTimeout(timer);
      timer = undefined;
      if (live && intervalMs > 0) timer = setTimeout(() => void (document.hidden ? schedule() : run()), intervalMs);
    };
    const run = async () => {
      inFlight = true;
      try {
        const value = await latest.current();
        if (live) setLoaded({ state: "ready", value });
      } catch (error) {
        if (live)
          setLoaded((prev) => (prev.state === "ready" ? prev : { state: "failed", error: error instanceof Error ? error.message : String(error) }));
      }
      inFlight = false;
      schedule();
    };
    // Coming back to a hidden page refreshes at once instead of waiting out the interval.
    const onVisible = () => {
      if (document.hidden || !live || inFlight || intervalMs <= 0) return;
      void run();
    };
    document.addEventListener("visibilitychange", onVisible);
    void run();
    return () => {
      live = false;
      if (timer) clearTimeout(timer);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [...deps, tick, intervalMs]);
  return [loaded, refresh];
}

/** The content width of an element, for charts that draw at a pixel width. */
export function useWidth<T extends HTMLElement>(): [(node: T | null) => void, number] {
  const [width, setWidth] = useState(0);
  const observer = useRef<ResizeObserver | null>(null);
  const ref = useCallback((node: T | null) => {
    observer.current?.disconnect();
    if (node === null) return;
    setWidth(Math.floor(node.getBoundingClientRect().width));
    observer.current = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry) setWidth(Math.floor(entry.contentRect.width));
    });
    observer.current.observe(node);
  }, []);
  return [ref, width];
}

/**
 * State kept in this browser too (an unsent launch draft, the AI model picked), read once and
 * written on every change; a browser that refuses storage keeps it for the page's life only.
 */
export function useStored<T>(key: string, initial: () => T, valid: (v: unknown) => v is T): [T, (next: T | ((prev: T) => T)) => void] {
  const [value, setValue] = useState<T>(() => {
    try {
      const raw = localStorage.getItem(key);
      if (raw !== null) {
        const parsed = JSON.parse(raw) as unknown;
        if (valid(parsed)) return parsed;
      }
    } catch {
      // storage unavailable or junk: start fresh
    }
    return initial();
  });
  useEffect(() => {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // storage unavailable: the value lives as long as the page
    }
  }, [key, value]);
  return [value, setValue];
}

/** The page language the app writes onto the root element (`zh-CN` or `en`), kept current. */
export function useLang(): "zh" | "en" {
  const read = () => (document.documentElement.lang.toLowerCase().startsWith("zh") ? "zh" : "en");
  const [lang, setLang] = useState<"zh" | "en">(read);
  useEffect(() => {
    const mo = new MutationObserver(() => setLang(read()));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["lang"] });
    return () => mo.disconnect();
  }, []);
  return lang;
}
