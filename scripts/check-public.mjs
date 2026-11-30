#!/usr/bin/env node
import { git, privatePath, publicFiles } from './public-files.mjs';
try {
  const files = await publicFiles();
  console.log(`PASS: ${files.length} tracked source files pass the public path, type and size checks.`);
  if (process.argv.includes('--history')) {
    const history = [...new Set((await git(['log', '--all', '--pretty=format:', '--name-only'])).split('\n').filter(Boolean))];
    const privateFiles = history.filter(privatePath);
    const retiredRelease = 'releases/notability.zip';
    const index = privateFiles.indexOf(retiredRelease);
    if (index !== -1) {
      const changes = await git([
        'log', '--all', '--full-history', '--diff-merges=separate', '--format=', '--raw',
        '--no-abbrev', '--no-renames', '--', retiredRelease,
      ]);
      const blobs = changes.split('\n')
        .filter(line => line.startsWith(':'))
        .flatMap(line => line.split(/\s+/, 4).slice(2, 4))
        .filter(hash => !/^0+$/.test(hash));
      if (blobs.length && blobs.every(hash => hash === 'a9ebe15f91e0adfcf25f23526756f3d7f0ffb75a')) {
        privateFiles.splice(index, 1);
        console.log('The formerly published model archive is still present in Git history.');
      }
    }
    if (privateFiles.length) {
      console.error(`Historical private paths found. Do not publish this checkout's Git history:\n${privateFiles.join('\n')}\nUse scripts/export-public.mjs for a new source tree without history.`);
      process.exitCode = 2;
    } else console.log('PASS: no private paths detected in reachable history. This is not a content or secret audit.');
  }
} catch (error) { console.error(`Error: ${error.message}`); process.exitCode = 1; }
