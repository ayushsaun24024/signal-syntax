import { skills } from '@/lib/data';
import { Badge } from '@/components/ui/badge';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Code, BrainCircuit, Cloud, Laptop, Award } from 'lucide-react';

const iconMap: { [key: string]: React.ReactNode } = {
  'Research Areas': <BrainCircuit className="h-6 w-6" />,
  'Model Architectures': <Code className="h-6 w-6" />,
  'Search & Retrieval': <Cloud className="h-6 w-6" />,
  'Frameworks & Tools': <Laptop className="h-6 w-6" />,
  'Programming Languages': <Award className="h-6 w-6" />,
};

const SkillsSection = () => {
  return (
    <section id="skills" className="py-20 lg:py-32 bg-secondary/30 border-y border-border">
      <div className="container mx-auto max-w-6xl">
        <p className="font-code text-sm uppercase tracking-widest text-accent mb-3 text-center">02 / Stack</p>
        <h2 className="text-center font-headline text-3xl font-extrabold tracking-tight text-foreground sm:text-4xl">
          Technical Skills
        </h2>
        <p className="mt-4 text-center text-lg text-muted-foreground">
          A collection of technologies and tools I am proficient in.
        </p>
        <div className="mt-12 grid grid-cols-1 gap-6 md:grid-cols-2">
          {Object.entries(skills).map(([category, skillList]) => (
            <Card key={category} className="border-border bg-card/60 backdrop-blur transition-colors hover:border-primary/40">
              <CardHeader>
                <div className="flex items-center gap-4">
                  <div className="rounded-lg bg-primary/10 p-2.5 text-primary">
                    {iconMap[category] || <Code className="h-6 w-6" />}
                  </div>
                  <CardTitle className="font-headline text-xl">{category}</CardTitle>
                </div>
              </CardHeader>
              <CardContent>
                <div className="flex flex-wrap gap-2">
                  {(skillList as string[]).map((skill) => (
                    <Badge key={skill} variant="secondary" className="text-sm font-normal">{skill}</Badge>
                  ))}
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      </div>
    </section>
  );
};
export default SkillsSection;
