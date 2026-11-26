/* Rasterize the manuscript SVG at its final print width. */
const sharp = require('sharp');

async function main() {
  const [source, target, requestedWidth, pointWidth] = process.argv.slice(2);
  const width = Number(requestedWidth);
  const density = Math.sqrt(72 * 72 * width / Number(pointWidth));
  let image = sharp(source, {density});
  let metadata = await image.metadata();
  if (Math.abs(metadata.width - width) > 2) {
    // libvips builds differ in their physical-unit SVG density handling.
    image = sharp(source, {density: 72 * width / Number(pointWidth)}).resize({width});
  }
  await image.flatten({background: '#fff'}).withMetadata({density: 400})
    .png({compressionLevel: 9}).toFile(target);
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
