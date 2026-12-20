import fs from 'fs';
import path from 'path';

// Fallback to production API URL if not set in Netlify env
const apiUrl = process.env.VITE_API_URL || "https://api.actualplate.tech";

// Since netlify.toml has base="web", cwd is the web folder
const templatePath = path.join(process.cwd(), 'index.html');
const outputPath = path.join(process.cwd(), 'dist', 'index.html');

console.log(`Injecting API_URL: ${apiUrl}`);
const html = fs.readFileSync(templatePath, 'utf8');
const newHtml = html.replace('{{API_URL}}', apiUrl);

if (!fs.existsSync('dist')) fs.mkdirSync('dist', { recursive: true });
fs.writeFileSync(outputPath, newHtml);
for (const asset of ['sse-lifecycle.js', 'preview-contract.js']) {
  fs.copyFileSync(
    path.join(process.cwd(), asset),
    path.join(process.cwd(), 'dist', asset),
  );
}
console.log('Built index.html and copied frontend contract helpers successfully');