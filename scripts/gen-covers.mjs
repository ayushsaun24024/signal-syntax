import { writeFileSync, mkdirSync } from 'fs';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const outDir = join(__dirname, '..', 'public', 'data', 'covers');
mkdirSync(outDir, { recursive: true });

const W = 800, H = 450;

function wrap(body, { id, c1, c2 }) {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
  <defs>
    <linearGradient id="bg-${id}" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0b1120"/>
      <stop offset="100%" stop-color="#111827"/>
    </linearGradient>
    <linearGradient id="accent-${id}" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="${c1}"/>
      <stop offset="100%" stop-color="${c2}"/>
    </linearGradient>
    <pattern id="grid-${id}" width="32" height="32" patternUnits="userSpaceOnUse">
      <path d="M 32 0 L 0 0 0 32" fill="none" stroke="#1e293b" stroke-width="1"/>
    </pattern>
    <radialGradient id="glow-${id}" cx="50%" cy="40%" r="60%">
      <stop offset="0%" stop-color="${c1}" stop-opacity="0.35"/>
      <stop offset="100%" stop-color="${c1}" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="${W}" height="${H}" fill="url(#bg-${id})"/>
  <rect width="${W}" height="${H}" fill="url(#grid-${id})"/>
  <rect width="${W}" height="${H}" fill="url(#glow-${id})"/>
  <g transform="translate(${W / 2}, ${H / 2 - 20})" stroke="url(#accent-${id})" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round">
    ${body}
  </g>
</svg>`;
}

const icons = {
  'asvspoof': {
    c1: '#38bdf8', c2: '#0ea5e9',
    body: `<path d="M-90,20 L-60,20 L-45,-30 L-20,50 L0,-40 L20,40 L45,-20 L60,20 L90,20" />
           <circle cx="0" cy="0" r="85" stroke-dasharray="6 10" opacity="0.5" />`
  },
  'srutilekhak': {
    c1: '#22d3ee', c2: '#0891b2',
    body: `<rect x="-18" y="-45" width="36" height="70" rx="18" />
           <path d="M-40,10 a40,40 0 0 0 80,0" />
           <line x1="0" y1="50" x2="0" y2="70" />
           <line x1="-22" y1="70" x2="22" y2="70" />`
  },
  'nutrition-openenv': {
    c1: '#34d399', c2: '#10b981',
    body: `<circle cx="0" cy="0" r="55" />
           <path d="M0,-55 A55,55 0 0 1 48,-27" fill="none" />
           <path d="M-40,-40 L40,40 M-40,40 L40,-40" opacity="0.4" />
           <circle cx="0" cy="0" r="8" fill="${'#34d399'}" stroke="none" />`
  },
  'streaming-lid': {
    c1: '#a78bfa', c2: '#8b5cf6',
    body: `<path d="M-90,0 L-60,0 L-45,-35 L-25,35 L-5,-50 L15,50 L35,-20 L55,20 L90,0" />
           <path d="M-70,-60 a95,95 0 0 1 0,120" opacity="0.5" />
           <path d="M70,-60 a95,95 0 0 0 0,120" opacity="0.5" />`
  },
  'llm-cf-movielens': {
    c1: '#fbbf24', c2: '#f59e0b',
    body: `<rect x="-70" y="-45" width="55" height="75" rx="6" />
           <rect x="15" y="-45" width="55" height="75" rx="6" />
           <path d="M-15,-10 L15,-10 M-15,10 L15,10" />
           <circle cx="0" cy="0" r="4" fill="#fbbf24" stroke="none" />`
  },
  'eventvision': {
    c1: '#f472b6', c2: '#ec4899',
    body: `<rect x="-70" y="-50" width="140" height="100" rx="10" />
           <circle cx="0" cy="0" r="25" />
           <circle cx="0" cy="0" r="6" fill="#f472b6" stroke="none" />
           <circle cx="-50" cy="-30" r="4" fill="#f472b6" stroke="none" />
           <circle cx="50" cy="30" r="4" fill="#f472b6" stroke="none" />`
  },
  'equiml': {
    c1: '#4ade80', c2: '#22c55e',
    body: `<path d="M-90,30 L-50,-10 L-15,15 L20,-40 L60,-5 L90,-30" />
           <line x1="-90" y1="55" x2="90" y2="55" opacity="0.4" />
           <line x1="-90" y1="-55" x2="-90" y2="55" opacity="0.4" />`
  },
  'bayesian': {
    c1: '#c084fc', c2: '#a855f7',
    body: `<path d="M-90,40 C-60,-60 -30,-60 0,0 C30,60 60,60 90,-40" />
           <path d="M-90,40 C-60,10 -30,10 0,35 C30,60 60,30 90,-10" opacity="0.5" />`
  },
  'video-action-transformer': {
    c1: '#fb7185', c2: '#f43f5e',
    body: `<rect x="-85" y="-50" width="170" height="100" rx="8" />
           <polygon points="-15,-20 -15,20 25,0" fill="#fb7185" stroke="none" />
           <rect x="-70" y="-35" width="24" height="20" rx="3" opacity="0.6" />
           <rect x="46" y="15" width="24" height="20" rx="3" opacity="0.6" />`
  },
  'deepfake': {
    c1: '#38bdf8', c2: '#6366f1',
    body: `<path d="M-90,10 L-65,10 L-50,-40 L-25,55 L0,-55 L25,45 L50,-25 L65,10 L90,10" />
           <path d="M-90,-10 L-65,-10 L-50,20 L-25,-35 L0,35 L25,-25 L50,15 L65,-10 L90,-10" opacity="0.35" />
           <circle cx="0" cy="0" r="80" stroke-dasharray="4 8" opacity="0.4" />`
  },
  'automatic-speaker-verification': {
    c1: '#22d3ee', c2: '#38bdf8',
    body: `<circle cx="0" cy="0" r="30" />
           <circle cx="0" cy="0" r="55" stroke-dasharray="3 10" opacity="0.6" />
           <circle cx="0" cy="0" r="80" stroke-dasharray="3 14" opacity="0.3" />
           <path d="M0,-30 L0,-50 M0,30 L0,50 M-30,0 L-50,0 M30,0 L50,0" />`
  },
  'vocoder': {
    c1: '#a78bfa', c2: '#f472b6',
    body: `<path d="M-90,0 Q-75,-50 -60,0 T-30,0 T0,0 T30,0 T60,0 T90,0" />
           <path d="M-90,0 Q-75,45 -60,0 T-30,0 T0,0 T30,0 T60,0 T90,0" opacity="0.4" />`
  },
  'single-object-tracking': {
    c1: '#4ade80', c2: '#22d3ee',
    body: `<rect x="-85" y="-50" width="170" height="100" rx="8" />
           <rect x="-30" y="-28" width="60" height="56" rx="6" stroke-dasharray="6 6" />
           <line x1="-85" y1="-50" x2="-45" y2="-23" opacity="0.5" />
           <line x1="85" y1="-50" x2="45" y2="-23" opacity="0.5" />
           <line x1="-85" y1="50" x2="-45" y2="23" opacity="0.5" />
           <line x1="85" y1="50" x2="45" y2="23" opacity="0.5" />`
  },
};

for (const [name, { c1, c2, body }] of Object.entries(icons)) {
  const svg = wrap(body, { id: name, c1, c2 });
  writeFileSync(join(outDir, `${name}.svg`), svg, 'utf8');
  console.log('wrote', name);
}
