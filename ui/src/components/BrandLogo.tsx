import { cn } from "@/lib/utils";

// Finmozhi wordmark. Rendered as text rather than an image so it inherits the
// surface colour: there is no Finmozhi logo PNG, and the upstream Dograh
// lockups are baked-in raster art in fixed colours. `inverse` forces the light
// treatment on an always-dark surface (the auth brand panel); `mark` renders
// the square favicon mark instead of the wordmark (the sidebar header).
// Height comes from the caller via className (e.g. "h-7").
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
      // eslint-disable-next-line @next/next/no-img-element
      <img
        src="/finmozhi-favicon.svg"
        alt="Finmozhi"
        className={cn("w-auto select-none", className)}
      />
    );
  }

  return (
    <span
      className={cn(
        "notranslate inline-flex select-none items-center text-2xl font-bold leading-none tracking-tight",
        inverse ? "text-zinc-50" : "text-foreground",
        className
      )}
      translate="no"
    >
      Finmozhi
    </span>
  );
}
