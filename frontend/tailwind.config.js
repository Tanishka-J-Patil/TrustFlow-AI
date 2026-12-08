/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        brand: {
          primary: '#2C2A4A',
          primaryHover: '#201E38',
          secondary: '#E5E3F8',
          secondarySoft: '#F3F2FC',
          surface: '#F7F7FB',
          card: '#FFFFFF',
          accent: '#2C2A4A',
          clear: '#059669',
          escalate: '#DC2626',
          review: '#D97706',
        }
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['Fira Code', 'monospace'],
      }
    },
  },
  plugins: [],
}
