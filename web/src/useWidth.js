import { useEffect, useState } from 'react';

// Width in px of the element the returned ref is attached to; follows resizes and remounts.
export function useWidth(fallback = 600) {
  const [el, setEl] = useState(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    if (!el) return undefined;
    const ro = new ResizeObserver(() => el.clientWidth && setWidth(Math.max(200, el.clientWidth)));
    ro.observe(el);
    if (el.clientWidth) setWidth(Math.max(200, el.clientWidth));
    return () => ro.disconnect();
  }, [el]);
  return [setEl, width];
}
