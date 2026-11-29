import Image from 'next/image';

const bio = "Research Engineer with 3 years of experience spanning software engineering and applied AI, with experience at Samsung R&D Institute India and Staqu Technologies. Experienced in building and scaling enterprise software systems and developing AI-powered products, including production-grade solutions across Speech and NLP. Currently focused on translating AI research and experimentation into practical applications, with experience developing, evaluating, and deploying machine learning systems for real-world use cases.";

const AboutSection = () => {
  return (
    <section id="about" className="py-20 lg:py-32">
      <div className="container mx-auto grid max-w-6xl grid-cols-1 items-center gap-12 md:grid-cols-3">
        <div className="col-span-1">
          <div className="relative aspect-square overflow-hidden rounded-2xl border border-border ring-1 ring-border/50">
            <div className="absolute inset-0 bg-gradient-to-tr from-primary/20 to-accent/20" />
            <Image
              src="/data/profilePic.png"
              alt="Ayush Saun"
              fill
              style={{ objectPosition: "center 25%" }}
              className="object-cover transition-transform duration-500 hover:scale-105"
              data-ai-hint="professional portrait"
            />
          </div>
        </div>
        <div className="md:col-span-2">
          <p className="font-code text-sm uppercase tracking-widest text-accent mb-3">01 / About</p>
          <h2 className="font-headline text-3xl font-extrabold tracking-tight text-foreground sm:text-4xl">
            About Me
          </h2>
          <div className="mt-6 space-y-4 text-muted-foreground">
            <p className="text-lg leading-relaxed">{bio}</p>
          </div>
        </div>
      </div>
    </section>
  );
};

export default AboutSection;
