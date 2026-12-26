/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#070F26',
          900: '#0B1739',
          800: '#132454',
          700: '#1D3370',
        },
        brand: {
          blue: '#2563EB',
          teal: '#0D9488',
          bg: '#F5F7FB',
          critical: '#DC2626',
          warning: '#D97706',
          safe: '#16A34A',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['JetBrains Mono', 'Consolas', 'monospace'],
      },
    },
  },
  plugins: [],
}
