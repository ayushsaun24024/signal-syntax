import { timeline } from '@/lib/data';
import { Briefcase } from 'lucide-react';

const ExperienceTimeline = () => {
  return (
    <section id="experience" className="py-20 lg:py-32">
      <div className="container mx-auto max-w-4xl">
        <p className="font-code text-sm uppercase tracking-widest text-accent mb-3 text-center">03 / Journey</p>
        <h2 className="text-center font-headline text-3xl font-extrabold tracking-tight text-foreground sm:text-4xl">
          Experience
        </h2>
        <p className="mt-4 text-center text-lg text-muted-foreground">
          My professional journey as a Research Engineer and Software Engineer.
        </p>
        <div className="relative mt-12 pl-6">
          <div className="absolute left-0 top-0 h-full w-px bg-gradient-to-b from-primary via-border to-transparent ml-[11px]"></div>
          {timeline.map((item, index) => (
            <div key={index} className="relative mb-10 pl-10">
              <div className="absolute -left-1.5 top-1 flex h-6 w-6 items-center justify-center rounded-full bg-primary text-primary-foreground ring-8 ring-background">
                <Briefcase size={14}/>
              </div>
              <div className="rounded-xl border border-border bg-card/40 p-5 transition-colors hover:border-primary/40">
                <p className="font-code text-sm text-accent">{item.date}</p>
                <h3 className="mt-1 font-headline text-xl font-semibold">{item.title}</h3>
                <h4 className="font-medium text-primary">{item.company}</h4>
                <ul className="mt-3 space-y-2">
                  {item.description.map((point, i) => (
                    <li key={i} className="flex gap-2 text-muted-foreground leading-relaxed">
                      <span className="mt-2.5 h-1 w-1 shrink-0 rounded-full bg-accent" />
                      <span>{point}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};

export default ExperienceTimeline;
