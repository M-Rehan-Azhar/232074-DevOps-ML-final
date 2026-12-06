import { Component, computed, input } from '@angular/core';

/** Ring gauge for a calibrated probability, with a tick at the decision threshold. */
@Component({
  selector: 'app-gauge',
  template: `
    <svg [attr.width]="size()" [attr.height]="size()" viewBox="0 0 120 120" role="img"
         [attr.aria-label]="label() + ' ' + pct() + ' percent'">
      <circle cx="60" cy="60" r="50" class="track" />
      <circle cx="60" cy="60" r="50" class="value" [class.hit]="value() >= threshold()"
              [attr.stroke-dasharray]="dash()" transform="rotate(-90 60 60)" />
      <line [attr.x1]="tick().x1" [attr.y1]="tick().y1" [attr.x2]="tick().x2" [attr.y2]="tick().y2"
            class="tick"><title>Decision threshold {{ (threshold() * 100).toFixed(1) }}%</title></line>
      <text x="60" y="58" class="num">{{ pct() }}<tspan class="unit">%</tspan></text>
      <text x="60" y="78" class="cap">{{ label() }}</text>
    </svg>
  `,
  styles: `
    :host { display: inline-block; line-height: 0; }
    circle { fill: none; stroke-width: 10; }
    .track { stroke: var(--line); }
    .value { stroke: var(--accent-soft); stroke-linecap: round; transition: stroke-dasharray .6s ease; }
    .value.hit { stroke: var(--accent); }
    .tick { stroke: var(--ink); stroke-width: 2; }
    .num { font: 700 28px var(--font); fill: var(--ink); text-anchor: middle; }
    .unit { font-size: 14px; font-weight: 600; fill: var(--muted); }
    .cap { font: 500 9.5px var(--font); fill: var(--muted); text-anchor: middle; letter-spacing: .04em; text-transform: uppercase; }
  `,
})
export class Gauge {
  readonly value = input.required<number>();
  readonly threshold = input<number>(0.5);
  readonly label = input<string>('');
  readonly size = input<number>(150);

  private readonly circumference = 2 * Math.PI * 50;
  readonly pct = computed(() => (this.value() * 100).toFixed(1));
  readonly dash = computed(() => `${this.value() * this.circumference} ${this.circumference}`);
  readonly tick = computed(() => {
    const a = this.threshold() * 2 * Math.PI - Math.PI / 2;
    return { x1: 60 + 42 * Math.cos(a), y1: 60 + 42 * Math.sin(a), x2: 60 + 58 * Math.cos(a), y2: 60 + 58 * Math.sin(a) };
  });
}
