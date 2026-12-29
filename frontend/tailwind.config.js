/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        cockpit: {
          950: '#070b14',
          900: '#0d1424',
          800: '#131d33',
          700: '#1c2a47',
        },
      },
    },
  },
  plugins: [],
};
