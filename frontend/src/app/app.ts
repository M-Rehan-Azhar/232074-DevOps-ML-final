import { Component, computed, inject, signal } from '@angular/core';
import { DecimalPipe, PercentPipe } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { FEATURES, Feature, FieldGroup, SAMPLE_RECORD } from './feature-schema';
import {
  Lever, ModelCard, Observed, Payload, PlanResponse, PredictResponse, PredictionService,
} from './prediction.service';
import { Gauge } from './gauge';
import { HourChart } from './hour-chart';

type Control = 'chips' | 'select' | 'slider' | 'number' | 'toggle';
type Value = string | number | null;

const DAY_NAMES = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'];
const GROUPS: { id: FieldGroup; title: string; hint: string }[] = [
  { id: 'account', title: 'Account', hint: 'Who is posting' },
  { id: 'timing', title: 'Timing', hint: 'When it goes out' },
  { id: 'content', title: 'Content', hint: 'What the post is' },
  { id: 'tone', title: 'Tone', hint: 'How it sounds' },
];
const STEPS: Record<string, number> = {
  sentiment_positive: 0.01, sentiment_negative: 0.01, sentiment_neutral: 0.01, toxicity_score: 0.1,
};

@Component({
  selector: 'app-root',
  imports: [FormsModule, DecimalPipe, PercentPipe, Gauge, HourChart],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  private api = inject(PredictionService);
  readonly staticDemo = this.api.staticDemo;

  readonly groups = GROUPS.map(g => ({ ...g, fields: FEATURES.filter(f => f.group === g.id) }));
  readonly tab = signal<'predict' | 'model'>('predict');
  values: Record<string, Value> = {};

  readonly apiState = signal<'checking' | 'online' | 'offline' | 'static'>('checking');
  readonly modelVersion = signal('');
  readonly card = signal<ModelCard | null>(null);

  readonly loading = signal(false);
  readonly planning = signal(false);
  readonly error = signal('');
  readonly result = signal<PredictResponse | null>(null);
  readonly plan = signal<PlanResponse | null>(null);
  readonly stale = signal(false);
  readonly lastHour = signal<number | null>(null);

  readonly maxShap = computed(() => {
    const r = this.result();
    return r ? Math.max(...r.explanation.rav.map(c => Math.abs(c.contribution)), 1e-6) : 1;
  });
  readonly finding = computed(() => {
    const c = this.card();
    if (!c) return null;
    return {
      reachAuc: c.heads.reach.test_metrics.roc_auc,
      reachFollowers: c.heads.reach.followers_only_baseline.roc_auc,
      ravAuc: c.heads.rav.test_metrics.roc_auc,
      ravFollowers: c.heads.rav.followers_only_baseline.roc_auc,
      eceBefore: c.heads.rav.test_metrics_uncalibrated.ece,
      eceAfter: c.heads.rav.test_metrics.ece,
    };
  });

  constructor() {
    this.reset();
    this.api.health().subscribe({
      next: h => { this.apiState.set(this.staticDemo ? 'static' : 'online'); this.modelVersion.set(h.model_version); },
      error: () => this.apiState.set('offline'),
    });
    this.api.modelCard().subscribe({ next: c => this.card.set(c), error: () => undefined });
  }

  // ---------------------------------------------------------------- form helpers
  control(f: Feature): Control {
    if (f.kind === 'category') return (f.options?.length ?? 0) <= 7 ? 'chips' : 'select';
    if (f.name === 'verified') return 'toggle';
    if (f.name === 'followers' || f.name === 'account_age_days') return 'number';
    return 'slider';
  }

  step(f: Feature) { return STEPS[f.name] ?? 1; }

  optionLabel(f: Feature, o: string) { return f.name === 'day_of_week' ? DAY_NAMES[+o] : o; }

  display(f: Feature): string {
    const v = this.values[f.name];
    if (v === null || v === undefined) return '—';
    if (f.name === 'hour_of_day') return `${String(v).padStart(2, '0')}:00`;
    if (f.name.startsWith('sentiment_')) return Number(v).toFixed(2);
    return String(v);
  }

  isWeekend() { return ['5', '6'].includes(String(this.values['day_of_week'])); }

  set(name: string, value: Value) { this.values[name] = value; this.touch(); }

  touch() { if (this.result()) this.stale.set(true); this.plan.set(null); }

  reset() {
    for (const f of FEATURES) {
      this.values[f.name] = f.kind === 'number' ? (f.name === 'verified' ? 0 : f.min ?? 0) : null;
    }
    Object.assign(this.values, { hour_of_day: 12, content_length: 120, num_hashtags: 2,
      sentiment_positive: 0.34, sentiment_negative: 0.33, sentiment_neutral: 0.33, toxicity_score: 10,
      followers: 5000, account_age_days: 365 });
    this.result.set(null); this.plan.set(null); this.error.set(''); this.stale.set(false);
  }

  loadSample() {
    this.values = { ...SAMPLE_RECORD };
    this.result.set(null); this.plan.set(null); this.error.set(''); this.stale.set(false);
  }

  private payload(): Payload | null {
    const out: Payload = {};
    for (const f of FEATURES) {
      const v = this.values[f.name];
      if (v === null || v === undefined || v === '') {
        this.error.set(`Please choose a value for “${f.label}”.`);
        return null;
      }
      if (f.kind === 'number') {
        const n = Number(v);
        if (!Number.isFinite(n) || (f.min !== undefined && n < f.min) || (f.max !== undefined && n > f.max)) {
          this.error.set(`“${f.label}” must be between ${f.min} and ${f.max}.`);
          return null;
        }
        out[f.name] = n;
      } else {
        out[f.name] = String(v);
      }
    }
    return out;
  }

  private apiError(err: { status?: number; staticDemo?: boolean; error?: { error?: string; fields?: Record<string, string> } }) {
    if (err.staticDemo) return err.error?.error ?? 'Static demo.';
    if (!err.status) return 'Cannot reach the API. Is the Flask backend running?';
    const fields = err.error?.fields ? ' — ' + Object.entries(err.error.fields).map(([k, v]) => `${k} ${v}`).join('; ') : '';
    return `API error ${err.status}: ${err.error?.error ?? 'request failed'}${fields}`;
  }

  // ---------------------------------------------------------------- actions
  predict() {
    this.error.set('');
    const body = this.payload();
    if (!body) return;
    this.loading.set(true);
    this.api.predict(body).subscribe({
      next: r => {
        this.result.set(r); this.stale.set(false); this.plan.set(null);
        this.lastHour.set(Number(body['hour_of_day'])); this.loading.set(false);
        if (!this.staticDemo) this.apiState.set('online');
      },
      error: e => { this.error.set(this.apiError(e)); this.loading.set(false); },
    });
  }

  findPlan() {
    const body = this.payload();
    if (!body) return;
    this.planning.set(true);
    this.api.plan(body).subscribe({
      next: p => { this.plan.set(p); this.planning.set(false); },
      error: e => { this.error.set(this.apiError(e)); this.planning.set(false); },
    });
  }

  applyPlan(i: number) {
    const s = this.plan()?.plans[i]?.settings;
    if (!s) return;
    Object.assign(this.values, { hour_of_day: s.hour_of_day, day_of_week: s.day_of_week,
      media_type: s.media_type, num_hashtags: s.num_hashtags });
    this.predict();
  }

  readonly leverKeys: Lever[] = ['hour_of_day', 'day_of_week', 'media_type', 'num_hashtags'];
  readonly leverName: Record<Lever, string> = {
    hour_of_day: 'Posting hour', day_of_week: 'Day of week', media_type: 'Media type', num_hashtags: 'Hashtags',
  };

  optionName(lever: string, option: string) { return lever === 'day_of_week' ? DAY_NAMES[+option] : option; }

  /** Shared linear scale (0-100 %) for a list of confidence intervals. */
  scale(list: Observed[]) {
    const lo = Math.min(...list.map(o => o.ci_low)) - 0.005;
    const hi = Math.max(...list.map(o => o.ci_high)) + 0.005;
    return (v: number) => ((v - lo) / (hi - lo)) * 100;
  }

  importance(head: 'reach' | 'rav') {
    const list = this.card()?.heads[head].feature_importance.slice(0, 8) ?? [];
    const max = Math.max(...list.map(i => i.importance), 1e-6);
    return list.map(i => ({ ...i, width: (i.importance / max) * 100 }));
  }
}
