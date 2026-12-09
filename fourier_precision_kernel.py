"""Finite Fourier-Bessel fits on exact rational modular images. No spectral data input."""
from fractions import Fraction
from flint import acb, arb, arb_mat, ctx, fmpq


def real(q):
    return arb(fmpq(q.numerator,q.denominator))


def dec(x):
    return x.mid().str(58,radius=False)


def reduced(point):
    x,y=point
    for _ in range(80):
        x-= (x+Fraction(1,2))//1
        norm=x*x+y*y
        if norm>=1:return x,y
        x,y=-x/norm,y/norm
    raise ArithmeticError('Modular reduction failed')


def training(q=55,heights=('0.23','0.30')):
    return [((j+Fraction('0.39'))/(2*q),Fraction(h)) for h in heights for j in range(q)]


class Basis:
    def __init__(self, points, n, bits):
        self.n=n;self.bits=bits
        heights=sorted({y for x,y in points}); self.heights=heights
        index={y:j for j,y in enumerate(heights)}
        self.pref=[]
        for x,y in points:
            root=real(y).sqrt(); sy=real(2*x)
            self.pref.append((index[y],[(root*(k*sy).sin_pi()).mid() for k in range(1,n+1)]))

    def values(self,r):
        kernels=[]
        for y in self.heights:
            values=[]
            for k in range(1,self.n+1):
                # Near a transition in the K algorithm, cancellation can cost
                # digits. Form the argument anew at each guard precision.
                for extra in (64,160,320,640):
                    with ctx.workprec(self.bits+extra):
                        z=acb(real(2*k*y)*arb.pi()).bessel_k(acb(0,r))
                        if z.imag.contains(0) and z.real.rel_accuracy_bits()>=self.bits+4:
                            value=z.real.mid();break
                else:raise ArithmeticError(f'Bessel evaluation failed at mode {k}, height {y}')
                values.append((value+arb(0)).mid())
            kernels.append(values)
        return [[(a*b).mid() for a,b in zip(pre,kernels[j])] for j,pre in self.pref]


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


class Fit:
    def __init__(self,n,bits):
        self.n=n; self.bits=bits
        points=training()
        self.base=Basis(points,n,bits);self.mapped=Basis(list(map(reduced,points)),n,bits)

    def evaluate(self,r):
        base=self.base.values(r); image=self.mapped.values(r)
        matrix=[[(u-v).mid() for u,v in zip(a,b)] for a,b in zip(base,image)]
        scales=[dot(col,col).sqrt().mid() for col in zip(*matrix)]
        assert all(s>0 for s in scales)
        a=arb_mat([[(c/s).mid() for c,s in zip(row[1:],scales[1:])] for row in matrix]); at=a.transpose()
        rhs=arb_mat([[-row[0]] for row in matrix]); gram=(at*a).mid()
        sol=gram.solve((at*rhs).mid()).entries()
        assert all(v.is_finite() for v in sol)
        coeff=[arb(1)]+[(v.mid()/s).mid() for v,s in zip(sol,scales[1:])]
        residual=[dot(row,coeff).mid() for row in matrix]
        b=[dot(row,coeff).mid() for row in base]; p=[dot(row,coeff).mid() for row in image]
        denom=((dot(b,b)+dot(p,p))/2).sqrt().mid()
        normalized=[(v/denom).mid() for v in residual]
        return coeff,normalized,dot(normalized,normalized).sqrt().mid()


def point(model,r):
    c,res,score=model.evaluate(r)
    return dict(r=dec(r),level=dec((arb(1)/4+r*r).mid()),a2=dec(c[1]),score=dec(score),
                coefficients=[dec(v) for v in c]),res


def high_case(n,bits,seed):
    ctx.prec=bits; fit=Fit(n,bits);r=arb(seed).mid();h=arb('1e-6').mid()
    steps=[];history=[]
    for i in range(4):
        row,res=point(fit,r);history.append(row)
        if i==3:break
        _,left,_=fit.evaluate((r-h).mid());_,right,_=fit.evaluate((r+h).mid())
        derivative=[((b-a)/(2*h)).mid() for a,b in zip(left,right)]
        delta=(-dot(res,derivative)/dot(derivative,derivative)).mid(); steps.append(dec(delta))
        r=(r+delta).mid()
        assert arb('404.01')<r*r+arb(1)/4<arb('407.54')
    return dict(id=f'direct_{bits}_{n}',path='direct',bits=bits,n=n,heights=['0.23','0.30'],
                fixed_seed=history[0],iterations=[{k:v for k,v in s.items() if k!='coefficients'} for s in history],
                step_delta_r=steps,estimate=history[-1])


def score_saved(base,image,row,shift_r='0',shift_a2='0'):
    r=(arb(row['r'])+arb(shift_r)).mid(); c=[arb(v).mid() for v in row['coefficients']]
    c[1]=(c[1]+arb(shift_a2)).mid()
    b=[dot(v,c) for v in base.values(r)]; p=[dot(v,c) for v in image.values(r)]
    residual=[u-v for u,v in zip(b,p)]
    return dec((2*dot(residual,residual)/(dot(b,b)+dot(p,p))).sqrt())
