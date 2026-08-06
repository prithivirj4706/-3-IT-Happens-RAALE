---
name: Studio Aesthetic
colors:
  surface: '#10131a'
  surface-dim: '#10131a'
  surface-bright: '#363941'
  surface-container-lowest: '#0b0e15'
  surface-container-low: '#191b23'
  surface-container: '#1d2027'
  surface-container-high: '#272a31'
  surface-container-highest: '#32353c'
  on-surface: '#e1e2ec'
  on-surface-variant: '#c2c6d6'
  inverse-surface: '#e1e2ec'
  inverse-on-surface: '#2e3038'
  outline: '#8c909f'
  outline-variant: '#424754'
  surface-tint: '#adc6ff'
  primary: '#adc6ff'
  on-primary: '#002e6a'
  primary-container: '#4d8eff'
  on-primary-container: '#00285d'
  inverse-primary: '#005ac2'
  secondary: '#d0bcff'
  on-secondary: '#3c0091'
  secondary-container: '#571bc1'
  on-secondary-container: '#c4abff'
  tertiary: '#ffb786'
  on-tertiary: '#502400'
  tertiary-container: '#df7412'
  on-tertiary-container: '#461f00'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#d8e2ff'
  primary-fixed-dim: '#adc6ff'
  on-primary-fixed: '#001a42'
  on-primary-fixed-variant: '#004395'
  secondary-fixed: '#e9ddff'
  secondary-fixed-dim: '#d0bcff'
  on-secondary-fixed: '#23005c'
  on-secondary-fixed-variant: '#5516be'
  tertiary-fixed: '#ffdcc6'
  tertiary-fixed-dim: '#ffb786'
  on-tertiary-fixed: '#311400'
  on-tertiary-fixed-variant: '#723600'
  background: '#10131a'
  on-background: '#e1e2ec'
  surface-variant: '#32353c'
typography:
  headline-xl:
    fontFamily: Hanken Grotesk
    fontSize: 48px
    fontWeight: '700'
    lineHeight: 56px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Hanken Grotesk
    fontSize: 32px
    fontWeight: '600'
    lineHeight: 40px
    letterSpacing: -0.01em
  headline-md:
    fontFamily: Hanken Grotesk
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
  body-lg:
    fontFamily: Inter
    fontSize: 18px
    fontWeight: '400'
    lineHeight: 28px
  body-md:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  label-md:
    fontFamily: JetBrains Mono
    fontSize: 14px
    fontWeight: '500'
    lineHeight: 20px
  label-sm:
    fontFamily: JetBrains Mono
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 16px
  headline-lg-mobile:
    fontFamily: Hanken Grotesk
    fontSize: 28px
    fontWeight: '600'
    lineHeight: 36px
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  base: 4px
  xs: 4px
  sm: 8px
  md: 16px
  lg: 24px
  xl: 48px
  container-max: 1280px
  gutter: 24px
---

## Brand & Style
The design system embodies a "Studio Aesthetic"—a sophisticated, developer-centric environment that blends technical precision with creative energy. It targets a professional audience in tech, SaaS, and creative engineering, evoking a sense of focused productivity and high-end toolsets. 

The style is **Modern Corporate with a Tech Edge**, utilizing a deep-space foundation to let content shine. It avoids unnecessary decoration, relying instead on purposeful color accents, crisp typography, and subtle layering to create a high-fidelity workspace feel.

## Colors
The palette is built on a deep, obsidian foundation to reduce eye strain and provide a premium "pro-tool" backdrop. 

- **Primary (#3B82F6):** A vibrant blue used for critical actions and brand presence.
- **Accent (#8B5CF6):** A technical violet reserved for highlights, active states, and creative callouts.
- **Background (#0F172A):** The master canvas, providing deep contrast.
- **Surface (#1E293B):** Elevated containers and cards that sit immediately above the background.
- **Text (#F8FAFC):** High-clarity off-white for maximum legibility without the harshness of pure white.

## Typography
The typographic system emphasizes clarity and a technical "studio" feel. 
- **Headlines:** Use **Hanken Grotesk** for a sharp, contemporary look with tight tracking for a refined editorial feel.
- **Body:** Use **Inter** for its neutral, systematic utility, ensuring long-form content is easy to digest.
- **Labels & Metadata:** Use **JetBrains Mono** to inject a developer-focused, precise aesthetic for status tags, code snippets, and small UI details.

## Layout & Spacing
This design system utilizes a **Fluid Grid** model with a strict 4px baseline rhythm. 

- **Desktop:** 12-column grid, 24px gutters, 48px side margins.
- **Tablet:** 8-column grid, 16px gutters, 24px side margins.
- **Mobile:** 4-column grid, 16px gutters, 16px side margins.

Spacing is used to group related information tightly (sm/md) while creating significant breathing room (xl) between major sections to maintain the minimalist studio vibe.

## Elevation & Depth
Depth is achieved through **Tonal Layers** rather than heavy shadows. 

1. **Floor:** Background (#0F172A).
2. **Surface:** Cards and main UI containers (#1E293B).
3. **Overlays:** Modals and menus use a slightly lighter version of the surface color with a subtle 1px border (#334155) to define edges against the dark background.
4. **Shadows:** When used, shadows are "Ambient Shadows"—ultra-diffused, 15% opacity black with a 20px blur, mimicking a soft overhead studio light.

## Shapes
The shape language is **Soft**. This provides enough radius to feel modern and accessible while maintaining a structured, architectural integrity. 

- Standard components (buttons, inputs) use 0.25rem (4px).
- Larger containers and cards use 0.5rem (8px).
- Interactive indicators (chips/status dots) may use full rounds, but the primary language remains structured.

## Components
- **Buttons:** Primary buttons use the Primary Blue (#3B82F6) with white text. Secondary buttons use a ghost style (outline) with the Primary Blue border.
- **Cards:** Background is Surface (#1E293B) with a subtle 1px border (#334155). No heavy shadows.
- **Input Fields:** Dark background (#0F172A) with a 1px border. On focus, the border transitions to the Primary Blue.
- **Chips:** Small, monospace (JetBrains Mono) labels with the Accent Purple (#8B5CF6) used for active states or highlights.
- **Status Indicators:** Use small, high-saturation pips for system health (Green/Yellow/Red) but keep all other UI chrome strictly within the blue/purple/slate spectrum.
- **Navigation:** Vertical sidebars are preferred to reinforce the "IDE/Studio" layout, using the Surface color to separate tools from the main workspace.