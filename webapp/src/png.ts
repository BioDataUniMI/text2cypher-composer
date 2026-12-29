export const CSS_DPI = 96;

function crc32(bytes: Uint8Array): number {
  let crc = ~0;
  for (const b of bytes) {
    crc ^= b;
    for (let i = 0; i < 8; i++) crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
  }
  return ~crc >>> 0;
}

/** Write the resolution into a PNG, so documents place it at its real size instead of guessing. */
export function withDpi(png: Uint8Array, dpi: number): Uint8Array<ArrayBuffer> {
  const chunk = new Uint8Array(21);
  const view = new DataView(chunk.buffer);
  const perMeter = Math.round(dpi / 0.0254);
  view.setUint32(0, 9);
  chunk.set([0x70, 0x48, 0x59, 0x73], 4); // "pHYs"
  view.setUint32(8, perMeter);
  view.setUint32(12, perMeter);
  chunk[16] = 1; // per meter
  view.setUint32(17, crc32(chunk.subarray(4, 17)));
  const header = 33; // signature and IHDR, which must come first
  const out = new Uint8Array(png.length + chunk.length);
  out.set(png.subarray(0, header));
  out.set(chunk, header);
  out.set(png.subarray(header), header + chunk.length);
  return out;
}

export interface Drawing { svg: string; width: number; height: number }

/** Draw an SVG as a PNG with the given number of pixels per inch. */
export async function toPng({ svg, width, height }: Drawing, dpi: number): Promise<Blob> {
  const image = new Image();
  image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
  await image.decode();
  const canvas = document.createElement("canvas");
  const scale = dpi / CSS_DPI;
  [canvas.width, canvas.height] = [Math.round(width * scale), Math.round(height * scale)];
  const blob = await new Promise<Blob | null>((resolve) => {
    const context = canvas.getContext("2d");
    if (!context) return resolve(null);
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(resolve, "image/png");
  });
  if (!blob) throw new Error("The image is too large for the browser. Choose a lower resolution, or SVG.");
  return new Blob([withDpi(new Uint8Array(await blob.arrayBuffer()), dpi)], { type: "image/png" });
}
