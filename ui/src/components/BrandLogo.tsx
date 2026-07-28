import { cn } from "@/lib/utils";

// Finmozhi lockup: the square mark plus the wordmark, drawn as text rather than
// raster art so it inherits whatever colour the surrounding surface sets.
//
// Colour is deliberately NOT pinned to a token here. Callers place this on the
// sidebar, the auth card and the dark auth panel, each of which sets its own
// foreground; hard-coding `text-foreground` made the wordmark disappear on
// surfaces whose text colour comes from a different token. `inverse` is the one
// exception, for an always-dark panel that sets no text colour of its own.
//
// Callers size it with a text-* class (e.g. "text-lg"). Upstream sized the old
// image lockups with h-*, which does nothing to text, so a bare h-* caller
// still gets the default size rather than an invisible element.
export function BrandLogo({
  className,
  inverse = false,
  mark = false,
}: {
  className?: string;
  inverse?: boolean;
  mark?: boolean;
}) {
  if (mark) {
    return (
      <span className={cn("notranslate inline-flex select-none items-center gap-1.5", className)} translate="no" style={{ color: "inherit" }}>
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src="/finmozhi-favicon.svg"
          alt=""
          aria-hidden
          className="shrink-0"
          style={{ width: "1.1em", height: "1.1em" }}
        />
        <span className="whitespace-nowrap font-bold" style={{ fontSize: "0.875rem", color: "inherit" }}>
          Finmozhi
        </span>
      </span>
    );
  }

  // Plain text that inherits the surrounding colour.
  //
  // data-fm-brand-replaced is REQUIRED, not decorative. The edge-injected
  // finmozhi-theme.css ships:
  //
  //   a[href="/"] span:not([data-fm-brand-replaced]) { display: none !important }
  //
  // It exists because finmozhi-patch.js used to swap Dograh's
  // <img src="dograh-mark.png"> for a <span> and hide everything else in the
  // brand link. This UI renders the wordmark in source, so the patch finds no
  // image to replace and creates nothing — leaving that rule to hide our span.
  // The attribute opts us out of it. Remove it only together with the edge
  // injection.
  return (
    <span
      className={cn("notranslate font-bold tracking-tight", inverse && "text-zinc-50", className)}
      translate="no"
      data-fm-brand-replaced="1"
    >
      Finmozhi
    </span>
  );
}
